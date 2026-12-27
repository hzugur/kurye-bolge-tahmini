"""Demo verisini üretir: rota.js (durak, süre, harita alanı, LR katsayıları, tezin test sonuçları),
xgb.js ve rf.js (tezdeki ayarlarla eğitilmiş ağaçlar).
Test seti yeniden ölçülmez: modeller kayıtlı test tahminleriyle karşılaştırılır, fark varsa durur.
Girdi: --kod tez_kod klasörü (09 ve 11 src içinde, test sonuçları outputs içinde), --sure new_travel_times.json
Çalıştırma: python hazirla.py --kod ../tez_kod --sure <yol>/new_travel_times.json [--model model_klasoru]
"""
import argparse
import base64
import gzip
import importlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from shapely import MultiPoint, Point, STRtree, unary_union, voronoi_polygons

# Süre tablosu elde olan test rotaları. Şehir, istasyon kodunun ait olduğu bölge
ROTALAR = ['RouteID_9475872b-287f-4c2c-8e29-887766a4e090', 'RouteID_d1a8c3dd-fa67-455c-a68d-af2fd6aa5d91',
           'RouteID_3f166f0e-fd2e-47ab-96a0-6cbc99cc6eef']
SEHIR = {'DSE': 'Seattle', 'DBO': 'Boston', 'DLA': 'Los Angeles'}
ap = argparse.ArgumentParser()
ap.add_argument('--kod', required=True); ap.add_argument('--sure', required=True)
ap.add_argument('--model', default='modeller'); ap.add_argument('--rota', nargs='+', default=ROTALAR)
ap.add_argument('--cikti', default=str(Path(__file__).resolve().parent / 'veri'))
a = ap.parse_args()
sys.path.insert(0, str(Path(a.kod) / 'src'))
k09 = importlib.import_module('09_karsilastirma')
k04 = importlib.import_module('04_sure_ozellikleri')
F = k09.FEATURES
O = Path(a.kod) / 'outputs'
MD = Path(a.model); MD.mkdir(exist_ok=True)
CK = Path(a.cikti); CK.mkdir(parents=True, exist_ok=True)


def js(ad, degisken, metin):
    (CK / ad).write_text(f'self.{degisken}={metin};\n', encoding='utf-8', newline='\n')


# 1) Modeller: varsa diskten, yoksa tezdeki ayarlarla eğitim rotalarında
ayar = json.loads((O / 'karsilastirma_test_ayarlar.json').read_text(encoding='utf-8'))
if not all((MD / f'{m}.pkl').exists() for m in ['LR', 'RF', 'XGB']):
    tr = k09.load(O, 'train'); tr = tr[tr.keep_b]
    X, y = tr[F].to_numpy(np.float32), tr.label.to_numpy()
    for m in ['LR', 'RF', 'XGB']:
        joblib.dump(k09.egit(m, ayar[m], X, y), MD / f'{m}.pkl')
model = {m: joblib.load(MD / f'{m}.pkl') for m in ['LR', 'RF', 'XGB']}

SURE = json.loads(Path(a.sure).read_text(encoding='utf-8'))


def rota_hazirla(rid):
    # 2) Tezdeki test tahminleriyle aynı mı
    tah = pd.read_parquet(O / 'karsilastirma_test_tahminler.parquet', filters=[('route_id', '==', rid)])
    f = pd.read_parquet(O / 'features.parquet', filters=[('route_id', '==', rid)])
    fk = f.merge(tah[['dp_id', 'candidate_zone', 'skor_LR', 'skor_RF', 'skor_XGB']], on=['dp_id', 'candidate_zone'])
    assert len(fk) == len(tah) > 0, 'rota test setinde değil'
    for m in model:
        p = model[m].predict_proba(fk[F].to_numpy(np.float32))[:, 1]
        assert np.abs(p + fk[f'skor_{m}']).max() < 1e-5, f'{m} tezdeki tahminle uyuşmuyor'

    # 3) Rota: duraklar gerçek teslimat sırasında
    st = pd.read_parquet(O / 'stops.parquet', filters=[('route_id', '==', rid)]).sort_values('actual_order')
    tt = SURE[rid]
    M = [[round(tt[p][q] * 10) for q in st.stop_id] for p in st.stop_id]
    st['zone_id'] = st.zone_id.astype(object).where(st.zone_id.notna(), '')   # boş = bölgesi kayıtlı değil
    zones = sorted(set(st.zone_id) - {''})
    lat0, lng0 = st.lat[~st.is_station.astype(bool)].mean(), st.lng[~st.is_station.astype(bool)].mean()
    xs = (st.lng - lng0) * 111320 * np.cos(np.radians(lat0)); ys = -(st.lat - lat0) * 111320
    xy = np.c_[xs, ys].round(1)

    # Harita alanı: her durağın çevresi, komşu bölgeyle ortadan bölünür
    bol = (st.zone_id != '').to_numpy()
    pts = [Point(p) for p in np.unique(xy[bol], axis=0)]
    hucre = list(voronoi_polygons(MultiPoint(pts), extend_to=MultiPoint(pts).buffer(400)).geoms)
    agac = STRtree(hucre)
    alan = []
    for z in zones:
        kendi = {tuple(p) for p in xy[(st.zone_id == z).to_numpy()]}
        idx = {int(i) for p in kendi for i in agac.query(Point(p), predicate='intersects')[:1]}
        g = unary_union([hucre[i] for i in idx]).intersection(unary_union([Point(p).buffer(130) for p in kendi]))
        g = g.buffer(-14).buffer(9).simplify(3)
        polys = [q for q in getattr(g, 'geoms', [g]) if q.area > 300]
        # numara için en büyük parçanın içinden bir nokta
        e = max(polys, key=lambda q: q.area).representative_point()
        alan.append(dict(d=''.join('M' + 'L'.join(f'{x:.0f} {y:.0f}' for x, y in q.exterior.coords[:-1]) + 'Z' for q in polys),
                         x=round(e.x), y=round(e.y)))

    # Bölge numarası yalnız bir ad: sabit tohumla karıştırılır, ne koda ne ziyaret sırasına bakar
    no = (np.random.default_rng(k09.SEED).permutation(len(zones)) + 1).tolist()
    ilk = [st.loc[st.zone_id == z, 'actual_order'].min() for z in zones]
    print(rid, 'numara ile ilk ziyaret arasındaki sıra korelasyonu', round(pd.Series(no).corr(pd.Series(ilk), method='spearman'), 2))
    return dict(
        sehir=SEHIR[st.station_code.iat[0][:3]], istasyon=st.station_code.iat[0], tarih=str(st.date.iat[0])[:10],
        lat=st.lat.tolist(), lng=st.lng.tolist(), xy=xy.tolist(), bolge=[zones.index(z) if z else -1 for z in st.zone_id],
        depo=int(np.flatnonzero(st.is_station.astype(bool))[0]), kod=zones, no=no, alan=alan, sure=M)


lr = model['LR']
sc, son = lr.steps[1][1], lr.steps[2][1]
assert lr.steps[0][1].kw_args == {'log': False}
genel = pd.read_csv(O / 'karsilastirma_test.csv', encoding='utf-8')
genel = genel[(genel.kume == '(b) ana')].set_index('yontem')
ortak = dict(
    ozellik=F,
    lr=dict(ort=sc.mean_.tolist(), olcek=sc.scale_.tolist(), kat=son.coef_[0].tolist(), sabit=float(son.intercept_[0])),
    genel={y: dict(oran=float(genel.hit1[y]), alt=float(genel.hit1_ga_alt[y]), ust=float(genel.hit1_ga_ust[y])) for y in ['B2', 'B3', 'LR', 'RF', 'XGB']},
    genel_n=[int(genel.n_kn['B2']), int(genel.n_rota['B2'])],
    rotalar=[rota_hazirla(rid) for rid in a.rota])
js('rota.js', 'VERI', json.dumps(ortak, ensure_ascii=False, separators=(',', ':')))

# 4) Ağaçlar: düğüm sırası önce sol dal. ozellik 255 = yaprak, +32 = eksik değer sola gider
def paket(agaclar):
    n = [len(o) for o, _, _ in agaclar]
    ham = (np.array([len(n)] + n, '<u4').tobytes() + b''.join(o.tobytes() for o, _, _ in agaclar)
           + b'\0' * (-sum(n) % 4) + b''.join(d.astype('<f4').tobytes() for _, d, _ in agaclar)
           + b''.join(s.astype('<u4').tobytes() for _, _, s in agaclar))
    return '"' + base64.b64encode(gzip.compress(ham, 9, mtime=0)).decode() + '"'


rf = []
for e in model['RF'].estimators_:
    t = e.tree_; yap = t.children_left < 0
    assert (t.children_left[~yap] == np.flatnonzero(~yap) + 1).all()
    es = t.threshold.astype(np.float32); buyuk = es.astype(float) > t.threshold
    es[buyuk] = np.nextafter(es[buyuk], np.float32(-np.inf))         # x <= eşik kararı birebir korunur
    rf.append((np.where(yap, 255, t.feature + 32 * t.missing_go_to_left).astype(np.uint8),
               np.where(yap, t.value[:, 0, 1], es), t.children_right[~yap]))
js('rf.js', 'RF_PAKET', paket(rf))

xgb = []
kok = json.loads(model['XGB'].get_booster().save_raw('json'))['learner']
assert json.loads(kok['learner_model_param']['base_score'])[0] == 0.5
for t in kok['gradient_booster']['model']['trees']:
    o, d, s = [], [], []

    def gez(i):
        n = len(o)
        d.append(t['split_conditions'][i])
        if t['left_children'][i] < 0:
            o.append(255); return
        o.append(t['split_indices'][i] + 32 * int(t['default_left'][i])); s.append(0); m = len(s) - 1
        gez(t['left_children'][i]); s[m] = len(o); gez(t['right_children'][i])
    gez(0)
    xgb.append((np.array(o, np.uint8), np.array(d, np.float32), np.array(s)))
js('xgb.js', 'XGB_PAKET', paket(xgb))
print({p.name: f'{p.stat().st_size / 1e6:.1f} MB' for p in CK.iterdir()})
