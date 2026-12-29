# Confidence bands (Section IV-F). Run in the folder holding features_fold*.csv and predictions_fold*.csv.
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CBC = ['WBC','RBC','HGB','HCT','MCV','MCH','MCHC','RDW','PLT','MPV']
IMG = ['pct_micro','pct_normal','pct_other','total_cells','avg_conf'] + [
    f'{k}_{s}' for k in ['diameter','pallor_ratio','mean_intensity','circularity','area'] for s in ['mean','std']]
F = [pd.read_csv(f'features_fold{k}.csv') for k in range(5)]
P = pd.concat(pd.read_csv(f'predictions_fold{k}.csv') for k in range(5))
drop = set(F[0][(F[0].label == 0) & (F[0].diameter_mean > 50)].patient_id)   # image-scale exclusion

def ensemble(Xtr, ytr, Xte):
    return np.mean([make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32,16), alpha=0.4, max_iter=500, early_stopping=True, random_state=s)
        ).fit(Xtr, ytr).predict_proba(Xte)[:,1] for s in range(10)], 0)

def limits(y, p, target=0.98):
    grid = np.arange(0.05, 0.96, 0.01)
    hi = next((t for t in grid[grid >= 0.5] if (p >= t).sum() and y[p >= t].mean() >= target), 0.95)
    lo = next((t for t in grid[grid <= 0.5][::-1] if (p <= t).sum() and 1 - y[p <= t].mean() >= target), 0.05)
    return round(float(lo), 2), round(float(hi), 2)

rows = []
for k, T in enumerate(F):
    T = T[~T.patient_id.isin(drop)]
    te = T.patient_id.isin(P[P.fold == k].patient_id)
    X = T[CBC + IMG].apply(pd.to_numeric, errors='coerce')
    Xtr, ytr = X[~te], T.label[~te].values
    inner = np.zeros(len(ytr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, ytr):
        inner[b] = ensemble(Xtr.iloc[a], ytr[a], Xtr.iloc[b])
    lo, hi = limits(ytr, inner)
    print('fold', k + 1, 'limits chosen on training data:', lo, hi)
    prob = ensemble(Xtr, ytr, X[te])
    rows.append(pd.DataFrame({'label': T.label[te].values, 'prob': prob, 'lo': lo, 'hi': hi}))
d = pd.concat(rows)

for name, lo, hi in (('fixed 0.40/0.70', 0.40, 0.70), ('chosen on training data', d.lo, d.hi)):
    healthy, anemia = d.prob <= lo, d.prob >= hi
    border = ~(healthy | anemia)
    correct = (d.prob >= 0.5) == d.label
    print('\n' + name)
    for n, m in (('healthy', healthy), ('borderline', border), ('anemia', anemia)):
        print(f'  {n}: {m.sum()} patients ({100*m.mean():.1f}%), anemic {int(d.label[m].sum())}, healthy {int((1-d.label[m]).sum())}')
    print(f'  errors: {(~correct).sum()}, in borderline: {(~correct & border).sum()}; correct outside borderline: {correct[~border].sum()}/{(~border).sum()}')
