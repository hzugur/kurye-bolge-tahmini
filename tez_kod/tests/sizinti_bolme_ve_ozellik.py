"""Bölme bütünlüğü ve süre dışı özelliklerin bağımsız yeniden hesabı (yalnız okur)."""
import sys,hashlib,numpy as np,pandas as pd
from pathlib import Path
KOK=Path(__file__).resolve().parents[1]
O=str(KOK/'outputs')+'/'
sys.path.insert(0,str(KOK/'src'))
sp=pd.read_parquet(O+'split.parquet');st=pd.read_parquet(O+'stops.parquet');dec=pd.read_parquet(O+'decisions.parquet')
print(sp.split.value_counts().to_dict(),'tekrarsiz',sp.route_id.is_unique)
from importlib import import_module
n=import_module('06_bolme').make_split(sp[['route_id','station_code']])
print('bolme yeniden uretildi',n.equals(sp.sort_values('route_id').reset_index(drop=True)))
# egitim/test arasinda ayni durak kumesine sahip rota
tr=set(sp[sp.split=='train'].route_id)
s=st[st.stop_type=='Dropoff'].copy();s['p']=s.lat.round(5).astype(str)+'_'+s.lng.round(5).astype(str)
sets=s.groupby('route_id').p.agg(frozenset)
from collections import defaultdict
inv=defaultdict(list)
for r,x in sets.items():
    if r in tr:
        for q in x: inv[q].append(r)
best=[]
for r,x in sets.items():
    if r in tr: continue
    c=defaultdict(int)
    for q in x:
        for t in inv.get(q,()): c[t]+=1
    best.append(max((v/len(x|sets[t]) for t,v in c.items()),default=0))
b=np.array(best);print('test rotasinin en benzer egitim rotasiyla durak Jaccard: medyan %.3f p99 %.3f max %.3f'%(np.median(b),np.quantile(b,.99),b.max()))
zs=s.dropna(subset=['zone_id']).assign(k=lambda d:d.station_code+d.zone_id)
a=set(zs[zs.route_id.isin(tr)].k);t=zs[~zs.route_id.isin(tr)].k.drop_duplicates();print('test zone adlarinin egitimde de gecen orani',t.isin(a).mean())
# travel_times gerektirmeyen ozellikleri, 04'u kullanmadan ham siradan yeniden hesapla (400 egitim rotasi)
f=pd.read_parquet(O+'features.parquet');rng=np.random.default_rng(1);R=set(rng.choice(sorted(tr),400,replace=False))
g=f[f.route_id.isin(R)];d=dec[dec.route_id.isin(R)&dec.labelable].set_index('dp_id')
C=dict(tuple(st[st.route_id.isin(R)].sort_values('actual_order').groupby('route_id')))
bad=0;m=0
Q={k:(v.zone_id.astype(object).where(v.zone_id.notna(),None).to_numpy(),) for k,v in C.items()}
for dp,x in g.groupby('dp_id'):
    r=d.loc[dp];z=Q[r.route_id][0];i=r.last_order;past=z[:i+1];cur=z[i];j=i
    while z[j]==cur: j-=1
    vis={q for q in z[:j+1] if q};al=[q for q in z if q];U=set(al)
    from collections import Counter
    if m==0 or r.route_id!=lr: tot=Counter(al);lr=r.route_id
    ps=Counter(q for q in past if q);cz=x.candidate_zone.to_numpy(object)
    ok=(x.visited.to_numpy()==[q in vis for q in cz]).all() and (x.cand_n_stops.to_numpy()==[tot[q] for q in cz]).all() and (x.cand_n_remaining.to_numpy()==[tot[q]-ps[q] for q in cz]).all() and np.allclose(x.progress,i/(len(z)-1),atol=1e-5) and (x.n_unvisited_zones==len(U-vis-{cur})).all() and (x.n_candidates==len(U)-1).all() and (z[i+1]==cz[x.label.to_numpy()==1][0]) and set(cz)==U-{cur}
    bad+=not ok;m+=1
print('bagimsiz yeniden hesap: KN',m,'uyusmayan',bad)
