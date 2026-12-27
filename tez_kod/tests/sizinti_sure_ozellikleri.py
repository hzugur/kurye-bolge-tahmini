"""Süre özelliklerinin ham süreden bağımsız yeniden hesabı ve gelecek karıştırma testi (10 eğitim rotası)."""
# 04'un ureten kodu kullanilmadan ham sureden tt ozellikleri + gelecek karistirma + negatif kontrol
import sys,json,numpy as np,pandas as pd
from pathlib import Path
KOK=Path(__file__).resolve().parents[1]
O=str(KOK/'outputs')+'/'
sys.path.insert(0,str(KOK/'src'))
from importlib import import_module
from ortak import DATA_DIR
f4=import_module('04_sure_ozellikleri');F=f4.FEATURE_NAMES
sp=pd.read_parquet(O+'split.parquet').set_index('route_id').split
T=json.load(open(DATA_DIR/'almrrc2021-data-training'/'model_apply_inputs'/'new_travel_times.json',encoding='utf-8'))
R=[r for r in T if sp.get(r)=='train'];print('rota (egitim)',len(R),'/',len(T))
st=pd.read_parquet(O+'stops.parquet',filters=[('route_id','in',R)]);dec=pd.read_parquet(O+'decisions.parquet',filters=[('route_id','in',R)]);dec=dec[dec.labelable]
fe=pd.read_parquet(O+'features.parquet',filters=[('route_id','in',R)])
rng=np.random.default_rng(42);n=ok=fu=ne=nt=0
eq=lambda a,b:np.allclose(np.asarray(a,float),np.asarray(b,float),rtol=1e-5,atol=1e-3,equal_nan=True)
for r in R:
    g=st[st.route_id==r].sort_values('actual_order');s=g.stop_id.to_numpy();z=[None if pd.isna(q) else q for q in g.zone_id];M=T[r]
    S=f4.route_static(g.drop(columns='actual_order'),M);o=dict(zip(g.stop_id,g.actual_order.astype(int)))
    for d in dec[dec.route_id==r].itertuples():
        x=fe[fe.dp_id==d.dp_id].sort_values('candidate_zone');lo=d.last_order;w=M[s[lo]]
        A=[[w[q] for q,k in zip(s,z) if k==c] for c in x.candidate_zone]
        B=[[w[q] for q,k in zip(s[lo+1:],z[lo+1:]) if k==c] for c in x.candidate_zone]
        mi=np.array([min(a) for a in A]);mr=np.array([min(b) if b else np.nan for b in B])
        n+=1;ok+=eq(mi,x.tt_min) and eq([np.mean(a) for a in A],x.tt_mean) and eq(mr,x.tt_min_rem) and eq([np.mean(b) if b else np.nan for b in B],x.tt_mean_rem) and eq(mi-mi.min(),x.tt_min_gap) and eq(mr-np.nanmin(mr),x.tt_min_rem_gap)
        def calc(oo):
            q=f4.route_features(S,oo,[(d.dp_id,lo,d.last_stop_id)]);return pd.DataFrame({k:np.concatenate(q[k]) for k in ['candidate_zone']+F}).sort_values('candidate_zone')
        fut=list(s[lo+1:]);p=rng.permutation(len(fut));fu+=all(eq(calc({**o,**{a:lo+1+int(j) for a,j in zip(fut,p)}})[k],x[k]) for k in F)
        if lo>1:
            a=s[rng.integers(1,lo)];b=fut[rng.integers(len(fut))];h=calc({**o,a:o[b],b:o[a]});nt+=1;ne+=any(not eq(h[k],x[k]) for k in F)
print('KN',n,'ham sureyle ayni',ok,'| gelecek karisinca ayni',fu,'| negatif kontrol degisen',ne,'/',nt)
