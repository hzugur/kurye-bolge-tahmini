"""Eğitim rotalarında sağlama modelleri: özellik çıkarma, karışık etiket, yeni istasyon."""
import sys,time,json,numpy as np
from pathlib import Path
KOK=Path(__file__).resolve().parents[1]
O=str(KOK/'outputs')+'/'
sys.path.insert(0,str(KOK/'src'))
from importlib import import_module
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
m=import_module('08_hiperparametre');F=m.FEATURES
f=m.load_train(KOK/'outputs')
import pandas as pd
sp=pd.read_parquet(O+'split.parquet')[['route_id','station_code']];f=f.merge(sp,on='route_id')
print('B2',m.evaluate(f,f.tt_min_rem.to_numpy()).hit1.mean())
one={c:max(m.evaluate(f,s*f[c].fillna(1e9*s).to_numpy()).hit1.mean() for s in (1,-1)) for c in F}
print({k:round(v,3) for k,v in sorted(one.items(),key=lambda x:-x[1])})
tr,va=next(GroupKFold(5,shuffle=True,random_state=42).split(f,groups=f.route_id))
rng=np.random.default_rng(0);rt=f.route_id.to_numpy();keep=set(rng.choice(np.unique(rt[tr]),2000,replace=False));tr=tr[np.isin(rt[tr],list(keep))]
def run(n,cols,tr,va,y=None):
    t=time.time();y=f.label.to_numpy() if y is None else y
    r=RandomForestClassifier(100,min_samples_leaf=10,max_features='sqrt',max_samples=.5,n_jobs=4,random_state=42).fit(f[cols].to_numpy(np.float32)[tr],y[tr])
    e=m.evaluate(f.iloc[va],-r.predict_proba(f[cols].to_numpy(np.float32)[va])[:,1]).mean();b=m.evaluate(f.iloc[va],f.tt_min_rem.to_numpy()[va]).mean()
    print(f'{n}: RF {e.hit1:.3f} B2 {b.hit1:.3f} ({time.time()-t:.0f}s)',flush=True)
z=[c for c in F if c.startswith('zid')]
run('23 ozellik',F,tr,va)
run('zone kodu yok',[c for c in F if c not in z],tr,va)
run('sira/ilerleme yok',[c for c in F if c not in('progress','n_unvisited_zones','visited','cand_n_remaining','n_candidates')],tr,va)
# etiket karistirma: KN icinde rastgele dagit
o=f.assign(r=rng.random(len(f))).sort_values(['dp_id','r']).index.to_numpy();y=np.zeros(len(f),int);dp=f.dp_id.to_numpy()[o];y[o[np.r_[True,dp[1:]!=dp[:-1]]]]=1
run('etiket karisik',F,tr,va,y)
# hic gorulmemis istasyonlar
sc=f.station_code.to_numpy();S=np.unique(sc);H=S[::4];va2=np.flatnonzero(np.isin(sc,H));tr2=np.flatnonzero(~np.isin(sc,H)&np.isin(rt,rng.choice(np.unique(rt),2600,replace=False)))
print('disarida',H);run('yeni istasyon',F,tr2,va2)
