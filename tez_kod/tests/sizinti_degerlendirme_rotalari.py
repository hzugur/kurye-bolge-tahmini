"""Amazon değerlendirme paketinden 1.000 rotada bölge kodu denemesi (tez test seti değil)."""
import json,re,numpy as np,time,sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from collections import Counter
t0=time.time()
from pathlib import Path
KOK=Path(__file__).resolve().parents[1]
O=str(KOK/'outputs')+'/'
sys.path.insert(0,str(KOK/'src'))
from ortak import DATA_DIR
D=DATA_DIR/'almrrc2021-data-evaluation'
R=json.load(open(D/'model_apply_inputs'/'eval_route_data.json',encoding='utf-8'));A=json.load(open(D/'model_score_inputs'/'eval_actual_sequences.json',encoding='utf-8'))
ids=sorted(R);rng=np.random.default_rng(42);ids=list(rng.choice(ids,1000,replace=False))
P=re.compile(r'^([A-Z]+)-(\d+)\.(\d+)([A-Z]+)$')
def z(s):
    m=P.match(s); return (m[1],int(m[2]),int(m[3]),ord(m[4][-1])-65) if m else None
def hav(a,b):
    a,b=np.radians(a),np.radians(b);d=b-a
    return 12742*np.arcsin(np.sqrt(np.sin(d[...,0]/2)**2+np.cos(a[...,0])*np.cos(b[...,0])*np.sin(d[...,1]/2)**2))
X=[];y=[];g=[];dp=[];n=0;bad=0;ret=0
for ri,k in enumerate(ids):
    S=R[k]['stops'];seq=sorted(A[k]['actual'],key=A[k]['actual'].get)
    st=[s for s in seq if S[s]['type']=='Station'];dep=np.array([S[st[0]]['lat'],S[st[0]]['lng']])
    seq=[s for s in seq if S[s]['type']!='Station']
    zone=[S[s]['zone_id'] if isinstance(S[s]['zone_id'],str) else None for s in seq]
    ll=np.array([(S[s]['lat'],S[s]['lng']) for s in seq])
    allz=[q for q in dict.fromkeys(zone) if q]
    idx={q:np.array([i for i,x in enumerate(zone) if x==q]) for q in allz}
    cen={q:ll[idx[q]].mean(0) for q in allz}
    visited=set()
    for i in range(len(seq)-1):
        if zone[i]: visited.add(zone[i])
        if zone[i]==zone[i+1] or zone[i] is None or zone[i+1] is None: continue
        c=zone[i];zc=z(c);rows=[]
        # aday: mevcut bolge disinda, teslim edilmemis duragi kalan
        for q in sorted(allz):
            if q==c: continue
            rem=idx[q][idx[q]>i]
            if not len(rem): continue
            d=hav(ll[i],ll[rem]);zq=z(q)
            if zc and zq: sim=[zc[0]==zq[0],abs(zq[1]-zc[1]),abs(zq[2]-zc[2]),abs(zq[3]-zc[3]),zq[2]-zc[2],zq[3]-zc[3],zc[:2]==zq[:2],zc[:3]==zq[:3]]
            else: sim=[-1]*8;bad+=1
            rows.append([d.min(),d.mean(),0,hav(cen[c],cen[q]),hav(dep,cen[q]),len(rem),len(idx[q]),q in visited,(i+1)/len(seq),*sim]);y.append(q==zone[i+1])
        o=np.argsort(np.argsort([r[0] for r in rows]))
        for r,oo in zip(rows,o): r[2]=oo
        X+=rows;g+=[ri]*len(rows);dp+=[n]*len(rows);n+=1
X=np.array(X,np.float32);y=np.array(y);g=np.array(g);dp=np.array(dp)
print('KN',n,'aday',len(y),'pozitif',y.sum(),'zone cozulemeyen aday',bad,round(time.time()-t0))
st=np.r_[0,np.flatnonzero(np.diff(dp))+1]
rg=g[st]
def hit(s): # beklenen Hit@1, esitlikte paylas
    mx=np.maximum.reduceat(s,st);top=s==mx[dp]
    return np.add.reduceat((top&y).astype(float),st)/np.add.reduceat(top.astype(float),st)
def ci(h):
    a=np.bincount(rg,h,1000);b=np.bincount(rg,minlength=1000);w=np.random.default_rng(0).integers(0,1000,(1000,1000))
    v=a[w].sum(1)/b[w].sum(1);return f'{h.mean():.3f} [{np.percentile(v,2.5):.3f}-{np.percentile(v,97.5):.3f}]'
print('en yakin bolge',ci(hit(-X[:,0])))
print('rastgele',ci(hit(np.zeros(len(y)))))
# ogrenmeyen kural: once ayni on ek+numara, sonra sayi+harf farki, sonra mesafe
s=-(1e6*(1-X[:,15])+1e3*(X[:,11]+X[:,12])+X[:,0]);print('kod kurali',ci(hit(s)))
F={'hepsi':list(range(17)),'mesafe (kod yok)':list(range(9)),'yalniz kod':list(range(9,17))}
for nme,f in F.items():
    p=np.zeros(len(y))
    for tr,te in GroupKFold(4).split(X,y,g):
        m=RandomForestClassifier(100,min_samples_leaf=10,max_features='sqrt',n_jobs=4,random_state=42).fit(X[tr][:,f],y[tr]);p[te]=m.predict_proba(X[te][:,f])[:,1]
    print('RF',nme,ci(hit(p)),round(time.time()-t0),flush=True)
np.random.seed(0)
