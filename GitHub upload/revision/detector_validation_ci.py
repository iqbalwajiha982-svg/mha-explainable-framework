import glob, os, numpy as np, pandas as pd, yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class

INPUT = os.environ.get('XAI_INPUT', '/kaggle/input')
WORK = os.environ.get('XAI_WORK', '/kaggle/working')
NAMES = ['microcytic', 'normal', 'other']
os.makedirs(f'{WORK}/ci', exist_ok=True)
index = {os.path.basename(p): p for e in ('jpg', 'png')
         for p in glob.glob(f'{INPUT}/**/*.{e}', recursive=True) if '/images/' in p}

records = []                                   # one entry per test image
class Keep(DetectionValidator):                # standard validator that also remembers each image
    def update_metrics(self, preds, batch):
        for i, pred in enumerate(preds):
            pb = self._prepare_batch(i, batch); pn = self._prepare_pred(pred)
            records.append((os.path.basename(pb['im_file']),
                            self._process_batch(pn, pb)['tp'][:, :1], pn['conf'].cpu().numpy(),
                            pn['cls'].cpu().numpy(), pb['cls'].cpu().numpy()))
        super().update_metrics(preds, batch)

def ap50(items):                               # AP@0.5 for the 3 classes
    r = ap_per_class(*[np.concatenate([x[j] for x in items]) for j in (1, 2, 3, 4)])
    out = np.full(3, np.nan); out[r[6]] = r[5][:, 0]
    return np.append(np.nanmean(out), out)     # mean, then each class

rng = np.random.default_rng(42); rows = []
for k in range(5):
    find = lambda n: glob.glob(f'{INPUT}/**/fold{k}/{n}', recursive=True)[0]
    paths = [index[os.path.basename(l.strip())] for l in open(find('test.txt')) if l.strip()]
    lst = f'{WORK}/ci/fold{k}.txt'; open(lst, 'w').write('\n'.join(paths))
    cfg = f'{WORK}/ci/fold{k}.yaml'
    yaml.safe_dump({'train': lst, 'val': lst, 'test': lst, 'names': NAMES}, open(cfg, 'w'))
    records.clear()
    res = YOLO(find('det/weights/best.pt')).val(validator=Keep, data=cfg, split='test',
                                                project=f'{WORK}/ci', name=f'fold{k}', exist_ok=True, plots=False)
    by = {}
    for r in records: by.setdefault(int(r[0].split('_')[0]), []).append(r)
    ids = list(by)
    point = ap50([r for i in ids for r in by[i]])
    boot = np.array([ap50([r for i in rng.choice(ids, len(ids)) for r in by[i]]) for _ in range(1000)])
    low, high = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    for c, n in enumerate(['all'] + NAMES):
        rows.append(dict(fold=k, cls=n, patients=len(ids), images=len(records),
                         AP50=point[c], low=low[c], high=high[c], standard=res.box.map50))
    pd.DataFrame(rows).to_csv(f'{WORK}/detector_ci_standard.csv', index=False)
    print(f'fold {k} done: mAP50 {point[0]:.3f} ({low[0]:.3f}-{high[0]:.3f}), standard check {res.box.map50:.3f}', flush=True)
print('FINISHED. Download detector_ci_standard.csv')
