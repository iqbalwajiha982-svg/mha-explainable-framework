# Leakage-free 5-fold evaluation. Run on Kaggle (GPU on).
# First run:  !pip install ultralytics==8.4.67
import glob, os, re
from collections import Counter, defaultdict
import cv2, numpy as np, pandas as pd, yaml
from ultralytics import YOLO
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------- PATHS (from your notebook; check them) ----------
BASE = '/kaggle/input/datasets/wajihaiqbal'
ANNOT = f'{BASE}/anemia-annotated-images/anemia annotated datset'
ANEMIC_DIRS = [f'{BASE}/anemia-new-dataset', f'{BASE}/anemia-annotated-images']
HEALTHY_DIRS = [f'{BASE}/new-healthy-dataset']
MASTER = f'{BASE}/new-master-table-mutlimodal/new master table 422/master_table_ENRICHED_final.csv'
OUT = '/kaggle/working/cv'
os.makedirs(OUT, exist_ok=True)

def tile_of(path):            # '0010_04_a_png.rf.xxx.jpg' -> (10, 4)
    m = re.match(r'(\d+)_(\d+)', os.path.basename(path))
    return (int(m.group(1)), int(m.group(2))) if m else None

def collect(folders):         # one file per tile, so no tile is counted twice
    tiles = {}
    for folder in folders:
        for p in sorted(glob.glob(folder + '/**/*.png', recursive=True) +
                        glob.glob(folder + '/**/*.jpg', recursive=True)):
            if tile_of(p):
                tiles.setdefault(tile_of(p), p)
    by_patient = defaultdict(list)
    for (pid, _), p in tiles.items():
        by_patient[pid].append(p)
    return by_patient

# ---------- DATA ----------
df = pd.read_csv(MASTER)
assert df.patient_id.is_unique
images = {'a': collect(ANEMIC_DIRS), 'h': collect(HEALTHY_DIRS)}
annotated = sorted(glob.glob(ANNOT + '/*/images/*.jpg'))
owner = [f'{tile_of(p)[0]}_a' for p in annotated]      # annotated images are all anemic
print(len(df), 'patients |', len(annotated), 'annotated images |', len(set(owner)), 'annotated patients')

CBC = ['WBC','RBC','HGB','HCT','MCV','MCH','MCHC','RDW','PLT','MPV']
IMG = ['pct_micro','pct_normal','pct_other','total_cells','avg_conf'] + [
    f'{k}_{s}' for k in ['diameter','pallor_ratio','mean_intensity','circularity','area']
    for s in ['mean','std']]

# ---------- FEATURES (same method as your notebook, cell 69) ----------
def measure_cell(crop):
    if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5: return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    area = int(np.sum(mask > 0))
    if area < 20: return None
    cp = gray[mask > 0]
    lo, hi = float(cp.min()), float(cp.max())
    pallor = 0.0 if hi - lo < 1 else float(np.sum((gray >= lo + 0.6*(hi - lo)) & (mask > 0))) / area
    circ = 0
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea); peri = cv2.arcLength(c, True)
        if peri > 0: circ = 4*np.pi*cv2.contourArea(c) / peri**2
    return dict(area=area, diameter=2*np.sqrt(area/np.pi), pallor_ratio=pallor,
                mean_intensity=float(cp.mean()), circularity=circ)

def patient_features(model, paths):
    counts, confs, meas = Counter(), [], defaultdict(list)
    for p in paths:
        img = cv2.resize(cv2.imread(p), (640, 640))
        for b in model(img, conf=0.25, verbose=False)[0].boxes:
            counts[int(b.cls[0])] += 1
            confs.append(float(b.conf[0]))
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            m = measure_cell(img[max(0,y1):y2, max(0,x1):x2])
            if m:
                for k, v in m.items(): meas[k].append(v)
    n = len(confs)
    f = {name: 100*counts[i]/n if n else 0 for i, name in enumerate(['pct_micro','pct_normal','pct_other'])}
    f.update(total_cells=n, avg_conf=np.mean(confs) if n else 0)
    for k in ['diameter','pallor_ratio','mean_intensity','circularity','area']:
        f[f'{k}_mean'] = np.mean(meas[k]) if meas[k] else 0
        f[f'{k}_std'] = np.std(meas[k]) if meas[k] else 0
    return f

# ---------- 5 FOLDS ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
allocation = []
for fold, (tr, te) in enumerate(cv.split(df, df.label)):
    done = f'{OUT}/predictions_fold{fold}.csv'
    test_ids = set(df.patient_id.iloc[te])

    # 1. split annotated images BY PATIENT
    dev = [i for i, o in enumerate(owner) if o not in test_ids]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    a, b = next(gss.split(dev, groups=[owner[i] for i in dev]))
    split = {'train': [dev[i] for i in a], 'val': [dev[i] for i in b],
             'test': [i for i, o in enumerate(owner) if o in test_ids]}
    ids = {k: {owner[i] for i in v} for k, v in split.items()}
    assert not (ids['train'] & ids['val']) and not ((ids['train'] | ids['val']) & test_ids)

    for pid in df.patient_id:
        role = next((k for k, v in ids.items() if pid in v), 'not annotated')
        allocation.append(dict(fold=fold, patient_id=pid,
                               fusion='test' if pid in test_ids else 'train', detector=role))
    if os.path.exists(done):
        continue

    # 2. train a NEW detector from COCO weights (never from your old best.pt)
    d = f'{OUT}/fold{fold}'; os.makedirs(d, exist_ok=True)
    for k, v in split.items():
        with open(f'{d}/{k}.txt', 'w') as fh:
            fh.write('\n'.join(annotated[i] for i in v))
    with open(f'{d}/data.yaml', 'w') as fh:
        yaml.safe_dump(dict(train=f'{d}/train.txt', val=f'{d}/val.txt', test=f'{d}/test.txt',
            names=['microcytic hypochromic rbc','normal rbc','other rbc']), fh)
    YOLO('yolov8s.pt').train(data=f'{d}/data.yaml', epochs=100, patience=20, imgsz=640,
        batch=16, cos_lr=True, close_mosaic=10, seed=42, project=d, name='det', exist_ok=True)
    model = YOLO(f'{d}/det/weights/best.pt')

    # 3. detector test on unseen patients (no conf=0.25 here)
    r = model.val(data=f'{d}/data.yaml', split='test', project=d, name='test', exist_ok=True)
    pd.DataFrame([dict(fold=fold, mAP50=r.box.map50, mAP50_95=r.box.map,
        precision=r.box.mp, recall=r.box.mr, images=len(split['test']),
        patients=len(ids['test']))]).to_csv(f'{OUT}/detector_fold{fold}.csv', index=False)

    # 4. image features from THIS detector, then MLP
    rows = []
    for pid in df.patient_id:
        number, group = pid.split('_')
        paths = images[group].get(int(number), [])
        assert paths, f'no images for {pid}'
        rows.append(dict(patient_id=pid, n_images=len(paths), **patient_features(model, paths)))
    old = df.drop(columns=[c for c in IMG + ['n_images'] if c in df.columns])
    table = old.merge(pd.DataFrame(rows), on='patient_id', how='left')
    table.to_csv(f'{OUT}/features_fold{fold}.csv', index=False)
    X = table[CBC + IMG].apply(pd.to_numeric, errors='coerce')
    mlp = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32,16), alpha=0.4, max_iter=500,
                      early_stopping=True, random_state=42))
    mlp.fit(X.iloc[tr], table.label.iloc[tr])
    pd.DataFrame(dict(fold=fold, patient_id=table.patient_id.iloc[te], label=table.label.iloc[te],
        prob=mlp.predict_proba(X.iloc[te])[:, 1])).to_csv(done, index=False)

# ---------- RESULTS ----------
pd.DataFrame(allocation).to_csv(f'{OUT}/patient_allocation.csv', index=False)
pred = pd.concat(pd.read_csv(f'{OUT}/predictions_fold{i}.csv') for i in range(5))
yhat = (pred.prob >= 0.5).astype(int)
print('Accuracy', accuracy_score(pred.label, yhat))
print('F1      ', f1_score(pred.label, yhat))
print('AUC     ', roc_auc_score(pred.label, pred.prob))
print(pd.concat(pd.read_csv(f'{OUT}/detector_fold{i}.csv') for i in range(5)))
