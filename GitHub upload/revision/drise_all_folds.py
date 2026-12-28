# D-RISE + deletion/insertion + EigenCAM on the 5 trained fold models (detector intervals: detector_validation_ci.py).
# No training. Kaggle, GPU on. First cell:  !pip install ultralytics==8.4.67
import glob, os, re, shutil
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from ultralytics import YOLO

INPUT  = os.environ.get('XAI_INPUT', '/kaggle/input')
OUT    = os.environ.get('XAI_OUT', '/kaggle/working/xai')
N_MASKS = int(os.environ.get('XAI_MASKS', 4000)); GRID, KEEP, BATCH = 16, 0.5, 32
CURVE_PER_IMAGE, STEPS = 3, 20
NAMES  = ['microcytic', 'normal', 'other']
DEV    = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(f'{OUT}/per_image', exist_ok=True)

# ---------- find the fold models and images ----------
def find(fold, name):
    hits = glob.glob(f'{INPUT}/**/fold{fold}/{name}', recursive=True)
    assert hits, f'Cannot find fold{fold}/{name}. Add the training notebook output with "Add Input".'
    return hits[0]
index = {os.path.basename(p): p for e in ('jpg', 'png') for p in glob.glob(f'{INPUT}/**/*.{e}', recursive=True)
         if f'{os.sep}images{os.sep}' in p}
FOLDS = {}
for k in range(5):
    names = [os.path.basename(l.strip()) for l in open(find(k, 'test.txt')) if l.strip()]
    missing = [n for n in names if n not in index]
    assert not missing, f'{len(missing)} images not found. Add the annotated images dataset with "Add Input".'
    FOLDS[k] = (find(k, 'det/weights/best.pt'), sorted(index[n] for n in names))
    print(f'fold {k}: {len(names)} test images')
patient = lambda p: int(re.match(r'(\d+)_', os.path.basename(p)).group(1))

def load_img(p):
    return cv2.cvtColor(cv2.resize(cv2.imread(p), (640, 640)), cv2.COLOR_BGR2RGB)
def to_t(a):
    return torch.from_numpy(a).permute(2, 0, 1).float().to(DEV) / 255
def load_gt(p):
    f = os.path.splitext(p.replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}'))[0] + '.txt'
    rows = []
    for l in open(f):
        v = [float(x) for x in l.split()]
        if len(v) < 5: continue
        if len(v) == 5:
            c, x, y, w, h = v; box = [x - w/2, y - h/2, x + w/2, y + h/2]
        else:                      # polygon label
            c, xs, ys = v[0], v[1::2], v[2::2]; box = [min(xs), min(ys), max(xs), max(ys)]
        rows.append([c] + [b * 640 for b in box])
    return np.array(rows).reshape(-1, 5)

def iou(a, b):                     # a: (n,4), b: (m,4) xyxy
    lt = torch.max(a[:, None, :2], b[None, :, :2]); rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    i = (rb - lt).clamp(0).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(0).prod(1)
    return i / (area(a)[:, None] + area(b)[None] - i + 1e-9)

@torch.no_grad()
def raw(net, x):                   # all candidate boxes and class scores, before NMS
    o = net(x); o = o[0] if isinstance(o, (list, tuple)) else o
    o = o.transpose(1, 2)
    xy, wh = o[..., :2], o[..., 2:4]
    return torch.cat([xy - wh/2, xy + wh/2], -1), o[..., 4:]

def similarity(boxes, scores, tbox, tcls):
    # D-RISE: best of IoU x class cosine similarity x confidence, for every target
    keep = scores.amax(1) > 0.001
    if keep.sum() == 0: return torch.zeros(len(tbox), device=DEV)
    b, s = boxes[keep], scores[keep]
    cos = F.normalize(tcls, dim=1) @ F.normalize(s, dim=1).T
    return (iou(tbox, b) * cos * s.amax(1)[None]).amax(1)

def make_masks(n, rng):
    ch = int(np.ceil(640 / GRID)); up = (GRID + 1) * ch
    grid = torch.from_numpy((rng.random((n, 1, GRID + 1, GRID + 1)) < KEEP).astype(np.float32))
    offs = rng.integers(0, ch, size=(n, 2))
    for i in range(0, n, BATCH):
        big = F.interpolate(grid[i:i+BATCH].to(DEV), size=(up, up), mode='bilinear', align_corners=False)
        yield torch.stack([big[j, :, offs[i+j, 0]:offs[i+j, 0]+640, offs[i+j, 1]:offs[i+j, 1]+640]
                           for j in range(len(big))])

def curve(net, img, blur, order, tbox, tcls, insert):
    # score of one detection while pixels are removed (deletion) or added (insertion), most salient first
    flat_i, flat_b = img.reshape(3, -1), blur.reshape(3, -1)
    frames = []
    for s in range(STEPS + 1):
        n = int(round(s / STEPS * order.numel()))
        x = (flat_b if insert else flat_i).clone()
        x[:, order[:n]] = (flat_i if insert else flat_b)[:, order[:n]]
        frames.append(x.reshape(3, 640, 640))
    v = []
    for i in range(0, len(frames), BATCH):
        bx, sc = raw(net, torch.stack(frames[i:i+BATCH]))
        v += [similarity(bx[j], sc[j], tbox, tcls)[0].item() for j in range(len(bx))]
    return float((np.sum(v) - (v[0] + v[-1]) / 2) / STEPS)

def eigencam(net, x, boxes):
    store = {}
    h = net.model[6].register_forward_hook(lambda m, i, o: store.update(a=o))
    raw(net, x[None]); h.remove()
    a = store['a'][0].float(); c, hh, ww = a.shape
    A = a.reshape(c, -1).T; A = A - A.mean(0)
    v = torch.linalg.svd(A, full_matrices=False).Vh[0]
    m = F.interpolate((A @ v).reshape(1, 1, hh, ww), (640, 640), mode='bilinear', align_corners=False)[0, 0]
    inside = torch.zeros(640, 640, dtype=torch.bool, device=DEV)
    for x1, y1, x2, y2 in boxes.int().tolist(): inside[max(y1,0):y2, max(x1,0):x2] = True
    if inside.any() and (~inside).any() and m[inside].mean() < m[~inside].mean(): m = -m
    return ((m - m.min()) / (m.max() - m.min() + 1e-9)).cpu().numpy()

# ---------- main loop ----------
image_rows = []
for fold, (weights, images) in FOLDS.items():
    yolo = YOLO(weights)
    net = yolo.model.to(DEV).eval().float()
    # (a) image properties of the test tiles
    for p in images:
        img, gt = load_img(p), load_gt(p)
        gb = torch.tensor(gt[:, 1:]).float()
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV); gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ov = iou(gb, gb); ov.fill_diagonal_(0)
        image_rows.append(dict(fold=fold, image=os.path.basename(p), patient=patient(p), brightness=gray.mean(),
            contrast=gray.std(), saturation=hsv[..., 1].mean(), sharpness=cv2.Laplacian(gray, cv2.CV_64F).var(),
            cells=len(gt), overlapping=float((ov.amax(1) > 0.1).float().mean()) if len(gb) else 0,
            **{f'n_{n}': int((gt[:, 0] == i).sum()) for i, n in enumerate(NAMES)}))

    # (b) D-RISE on the first test image of EVERY test patient in this fold
    first = {}
    for p in images: first.setdefault(patient(p), p)
    for num, (pid, p) in enumerate(sorted(first.items())):
        done = f'{OUT}/per_image/fold{fold}_patient{pid}.csv'
        if os.path.exists(done): continue
        rng = np.random.default_rng(1000 * fold + pid)
        img_np, gt = load_img(p), load_gt(p)
        img = to_t(img_np)
        boxes, scores = raw(net, img[None])
        det = yolo.predict(cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR), conf=0.25, iou=0.7, verbose=False, device=DEV)[0].boxes
        tb, tc = det.xyxy.to(DEV).float(), det.cls.long().to(DEV)
        gb = torch.tensor(gt[:, 1:], device=DEV).float()
        if not len(tb) or not len(gb): continue
        m = iou(tb, gb)                      # keep correct detections only
        ok = ((m >= 0.5) & (tc[:, None] == torch.tensor(gt[:, 0], device=DEV).long()[None])).any(1)
        tb, tc = tb[ok], tc[ok]
        if not len(tb): continue
        cand = iou(tb, boxes[0]).argmax(1)   # class-score vector of each target
        tvec = scores[0][cand]
        sal = torch.zeros(len(tb), 640, 640, device=DEV)
        for masks in make_masks(N_MASKS, rng):
            bx, sc = raw(net, img[None] * masks)
            w = torch.stack([similarity(bx[j], sc[j], tb, tvec) for j in range(len(bx))])   # (batch, targets)
            sal += torch.einsum('bt,bhw->thw', w, masks[:, 0])
        flat = sal.reshape(len(tb), -1).argmax(1)
        px, py = (flat % 640).float(), (flat // 640).float()
        hit = (px >= tb[:, 0]) & (px <= tb[:, 2]) & (py >= tb[:, 1]) & (py <= tb[:, 3])
        dist = torch.hypot(px - (tb[:, 0] + tb[:, 2]) / 2, py - (tb[:, 1] + tb[:, 3]) / 2)
        rows = [dict(fold=fold, patient=pid, det=i, cls=NAMES[tc[i]], hit=int(hit[i]),
                     chance=float((tb[i, 2]-tb[i, 0]) * (tb[i, 3]-tb[i, 1]) / 640**2), distance=float(dist[i]))
                for i in range(len(tb))]
        blur = to_t(cv2.GaussianBlur(img_np, (0, 0), 10))
        for i in rng.choice(len(tb), min(CURVE_PER_IMAGE, len(tb)), replace=False):
            orders = {'drise': torch.argsort(sal[i].flatten(), descending=True),
                      'random': torch.from_numpy(rng.permutation(640 * 640)).to(DEV)}
            for nm, o in orders.items():
                rows[i][f'deletion_{nm}'] = curve(net, img, blur, o, tb[i:i+1], tvec[i:i+1], False)
                rows[i][f'insertion_{nm}'] = curve(net, img, blur, o, tb[i:i+1], tvec[i:i+1], True)
        pd.DataFrame(rows).to_csv(done, index=False)
        if num == 0:                          # example figure + EigenCAM for this fold
            pick = rng.choice(len(tb), min(6, len(tb)), replace=False)
            fig, ax = plt.subplots(2, 6, figsize=(12, 4.2))
            for a in ax.flat: a.axis('off')
            for c, i in enumerate(pick):
                x1, y1, x2, y2 = tb[i].tolist()
                for r_ in (0, 1): ax[r_, c].imshow(img_np)
                ax[0, c].add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec='lime', lw=1.5))
                ax[1, c].imshow(sal[i].cpu().numpy(), cmap='jet', alpha=0.6)
                ax[0, c].set_title(NAMES[tc[i]], fontsize=8)
            plt.tight_layout(); plt.savefig(f'{OUT}/drise_fold{fold}.png', dpi=200); plt.close()
            cam = eigencam(net, img, tb)
            fig, ax = plt.subplots(1, 2, figsize=(6, 3))
            ax[0].imshow(img_np); ax[1].imshow(img_np); ax[1].imshow(cam, cmap='jet', alpha=0.5)
            for a in ax: a.axis('off')
            plt.tight_layout(); plt.savefig(f'{OUT}/eigencam_fold{fold}.png', dpi=200); plt.close()
        print(f'fold {fold}: patient {num+1}/{len(first)} done, {len(tb)} cells, hit rate {hit.float().mean():.3f}', flush=True)

pd.DataFrame(image_rows).to_csv(f'{OUT}/test_image_properties.csv', index=False)

# ---------- D-RISE summary ----------
d = pd.concat(pd.read_csv(f) for f in glob.glob(f'{OUT}/per_image/*.csv'))
d.to_csv(f'{OUT}/drise_all_detections.csv', index=False)
print('cells', len(d), 'patients', len(d.groupby(['fold', 'patient'])))
print('hit rate', d.hit.mean(), 'chance', d.chance.mean(), 'median distance', d.distance.median())
print(d.groupby('cls').hit.agg(['mean', 'size']))
print(d[[c for c in d if c.startswith(('deletion', 'insertion'))]].mean())
shutil.make_archive(os.path.join(os.path.dirname(OUT), 'xai_results'), 'zip', OUT)
print('FINISHED. Download xai_results.zip')
