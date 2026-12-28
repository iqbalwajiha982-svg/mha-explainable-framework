import pandas as pd, numpy as np, glob, json
from sklearn.metrics import *
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
U='./'   # folder with the fold CSV files written by leakage_free_cv.py
g=lambda s:sorted(glob.glob(U+'*'+s),key=lambda f:f.split(s[:-6])[1] if '*' in s else f)
def gl(k): return sorted(glob.glob(U+f'*{k}_fold*.csv'),key=lambda f:f.split(k+'_')[1])
P=pd.concat(pd.read_csv(f) for f in gl('predictions'))
F=[pd.read_csv(f) for f in gl('features')]
t=F[0]; drop=set(t[(t.label==0)&(t.diameter_mean>50)].patient_id)
CBC=['WBC','RBC','HGB','HCT','MCV','MCH','MCHC','RDW','PLT','MPV']
PROP=['pct_micro','pct_normal','pct_other','total_cells','avg_conf']
MOR=[f'{k}_{s}' for k in ['diameter','pallor_ratio','mean_intensity','circularity','area'] for s in ['mean','std']]
IMG=PROP+MOR
sets={'CBC only':CBC,'Image proportions':PROP,'Image morphometrics':MOR,'Image full':IMG,'Fused':CBC+IMG}
def m(y,p):
    h=(p>=.5).astype(int)
    return dict(acc=accuracy_score(y,h),prec=precision_score(y,h),sens=recall_score(y,h),spec=recall_score(y,h,pos_label=0),f1=f1_score(y,h),auc=roc_auc_score(y,p),brier=brier_score_loss(y,p))
def run(cs,make,seeds):
    out=[]
    for k,T in enumerate(F):
        T=T[~T.patient_id.isin(drop)]
        te=T.patient_id.isin(P[P.fold==k].patient_id)
        X=T[cs].apply(pd.to_numeric,errors='coerce')
        ps=np.array([make(s).fit(X[~te],T.label[~te]).predict_proba(X[te])[:,1] for s in seeds])
        d=pd.DataFrame({'patient_id':T.patient_id[te].values,'fold':k,'label':T.label[te].values,'prob':ps.mean(0)})
        for i,s in enumerate(seeds): d[f's{s}']=ps[i]
        out.append(d)
    return pd.concat(out)
mlp=lambda s:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),alpha=0.4,max_iter=500,early_stopping=True,random_state=s))
lr=lambda s:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=5000))
rng=np.random.default_rng(42)
R={};idx=None
for nm,cs in sets.items():
    d=run(cs,mlp,range(10)); R[nm]=d
    y,p=d.label.values,d.prob.values
    if idx is None: idx=[rng.integers(0,len(y),len(y)) for _ in range(2000)]
    B=[m(y[i],p[i]) for i in idx]
    print('MLP',nm,len(y),{k:(round(v,3),*np.percentile([b[k] for b in B],[2.5,97.5]).round(3).tolist()) for k,v in m(y,p).items()})
    ss=[m(y,d[f's{s}'].values) for s in range(10)]
    print('  seeds',{k:(round(min(x[k] for x in ss),3),round(max(x[k] for x in ss),3)) for k in ['acc','spec','sens','auc']})
    l=run(cs,lr,[0]); print('  LR ',{k:round(v,3) for k,v in m(l.label.values,l.prob.values).items()})
    R['LR '+nm]=l
d=R['Fused'];y,p=d.label.values,d.prob.values
print(confusion_matrix(y,(p>=.5).astype(int)))
bins=np.clip((p*10).astype(int),0,9)
print('ECE',sum(abs(y[bins==b].mean()-p[bins==b].mean())*(bins==b).mean() for b in range(10) if (bins==b).any()))
print(d.assign(c=(d.prob>=.5)==d.label).groupby('fold').agg(acc=('c','mean'),n=('c','size'),an=('label','sum')))
# paired bootstrap differences
for o in ['CBC only','Image full','LR Fused']:
    q=R[o].set_index('patient_id').loc[d.patient_id].prob.values
    for k in ['acc','auc']:
        df=[m(y[i],p[i])[k]-m(y[i],q[i])[k] for i in idx]
        print('diff fused-',o,k,round(m(y,p)[k]-m(y,q)[k],3),np.percentile(df,[2.5,97.5]).round(3))
T=t[~t.patient_id.isin(drop)]
print(len(T),T.label.value_counts(),T.total_cells.sum(),T.n_images.sum())
for c in ['diameter_mean','pallor_ratio_mean','circularity_mean','mean_intensity_mean','pct_micro','pct_normal','pct_other','total_cells','MCV','HGB','MCH']:
    a,h=T[T.label==1][c],T[T.label==0][c]
    from scipy.stats import mannwhitneyu
    print(c,round(a.mean(),3),round(a.std(),3),round(h.mean(),3),round(h.std(),3),'auc',round(roc_auc_score(T.label,T[c].fillna(T[c].median())),3),mannwhitneyu(a.dropna(),h.dropna()).pvalue)
a=T[T.label==1];print('anemic n',len(a),'MCV>=80',(a.MCV>=80).sum(),'HGB>=12',(a.HGB>=12).sum(),'MCH>=27',(a.MCH>=27).sum())
print(T[CBC].isna().sum().to_dict())
al=pd.read_csv(glob.glob(U+'*patient_allocation.csv')[0]); al=al[~al.patient_id.isin(drop)]
print(al.groupby(['fold','detector']).size().unstack(), al.columns.tolist()); print(al.head())
for i in ['101','x']: pass
pd.to_pickle((R,T,al,sorted(drop)),'r363.pkl')
