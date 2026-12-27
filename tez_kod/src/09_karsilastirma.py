"""09: B2, B3 (bölge kodu kuralı), RF, XGBoost, lojistik regresyon (LR) ve sinir ağının (MLP)
aynı kümede, aynı ölçütlerle karşılaştırması.

Varsayılan mod PROVA: test setine dokunmaz. Eğitim rotalarının %15'i (rota bazlı) geçici sınama kısmı olur.
Test seti yalnız --testi-ac ile açılır. Modeller bir kez çalışır, aday bazındaki skorlar hemen
karsilastirma_test_tahminler.parquet dosyasına yazılır. Dosya varsa modeller yeniden çalıştırılmaz,
tablolar kayıtlı skorlardan üretilir.
Ayarlar hp_en_iyi.json (RF, XGB) ve hp_en_iyi_ek.json (LR, MLP) dosyalarından okunur; LR ve MLP'yi 11_ek_modeller.py kurar.
Dört modelden biri eksikse test seti açılmaz. --prova-ayar yalnız provada, arama bitmeden kodu denemek içindir.
Küme: (b) lokal, cand_n_remaining > 0. Ek satırlar: (a) sağlamlık, tek seçenek hariç, geri dönüş.
Modeller yalnız (b) eğitim kümesinde eğitilir. Fark satırları rota düzeyinde eşleştirilmiş bootstrap (%95 GA).
B3 (karar: Uğur, 22 Ara): eğitilmeyen kural. Önce aynı üst bölge (H-N), sonra |M farkı| + |X harf farkı|, sonra tt_min_rem.
  Üst bölge farklıysa ya da kod çözülemiyorsa yalnız süre belirler.
Alt gruplar (araştırma sorusu 5) test açılmadan, yalnız eğitim rotalarına bakılarak sabitlendi: ALT_* sabitleri.
Yer: tez_kod/src/ içine kopyala. Çalıştırma: python tez_kod/src/09_karsilastirma.py [--prova-ayar | --testi-ac]
"""
import argparse
import importlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from ortak import out_dir, SEED

b05 = importlib.import_module('05_baseline')
b08 = importlib.import_module('08_hiperparametre')
FEATURES = b08.FEATURES
METRIK = ['hit1', 'hit3', 'mrr']
N_BOOT = 1000
MODELLER = ['RF', 'XGB', 'LR', 'MLP']
# Raporlanacak farklar test açılmadan sabitlendi
FARKLAR = ([('B3', 'B2')] + [(m, b) for b in ['B2', 'B3'] for m in MODELLER]
           + [('XGB', 'RF'), ('XGB', 'LR'), ('XGB', 'MLP')])
# Alt grup sınırları: eğitim rotalarının yaklaşık üçte birlikleri. Test sonucuna bakıp DEĞİŞTİRME.
ALT_ROTA = [0, 137, 162, np.inf]          # rotadaki teslimat durağı sayısı
ALT_ASAMA = [0, 1 / 3, 2 / 3, 1]          # progress
ALT_FARK = [-0.001, 30, 70, np.inf]       # en yakın iki kalan adayın tt_min_rem farkı (sn); ilk grup "kararsız"


def load(d, taraf):
    ek = ['dp_id', 'route_id', 'candidate_zone', 'label', 'keep_a', 'keep_b']
    split = pd.read_parquet(d / 'split.parquet')
    rotalar = split.loc[split.split == taraf, 'route_id'].tolist()
    f = pd.read_parquet(d / 'features.parquet', columns=ek + FEATURES, filters=[('route_id', 'in', rotalar)])
    f = f[(f.keep_a | f.keep_b) & (f.cand_n_remaining > 0)].reset_index(drop=True)
    assert set(f.route_id) <= set(rotalar) and (f.groupby('dp_id').label.sum() == 1).all()
    return f


def b3_skoru(f):
    """Küçük = iyi. Kod farkı süreden, üst bölge kod farkından önce gelir."""
    assert f.tt_min_rem.max() < 1e5
    ayni = f.zid_same_l1n1.to_numpy() == 1
    fark = np.where(ayni, (f.zid_d_n2 + f.zid_d_l2).to_numpy(float), 0.0)
    return np.where(ayni, 0.0, 1e9) + 1e5 * fark + f.tt_min_rem.to_numpy(float)


def ana_gruplar(bilgi):
    n_rem = bilgi.n_rem
    return [('(b) ana', bilgi.keep_b), ('(b) tek seçenek hariç', bilgi.keep_b & (n_rem > 1)),
            ('(b) geri dönüş', bilgi.keep_b & bilgi.geri), ('(a) sağlamlık', bilgi.keep_a)]


def alt_gruplar(bilgi):
    b = bilgi.keep_b
    out = []
    for ad, s, sinir, etiket in [
            ('rota büyüklüğü', bilgi.n_durak, ALT_ROTA, ['≤137 durak', '138–162 durak', '>162 durak']),
            ('rota aşaması', bilgi.progress, ALT_ASAMA, ['baş', 'orta', 'son']),
            ('en yakın iki adayın farkı', bilgi.fark, ALT_FARK, ['≤30 sn (kararsız)', '30–70 sn', '>70 sn'])]:
        g = pd.cut(s, sinir, labels=etiket)
        out += [(f'{ad}: {e}', b & (g == e)) for e in etiket]
    out += [(f'istasyon: {i}', b & (bilgi.station_code == i)) for i in sorted(bilgi.station_code.unique())]
    return out


def tablo(per, bilgi, alt):
    """per: yöntem -> KN bazında metrikler (aynı dp_id indeksi). alt: (ad, maske) listesi."""
    rows = []
    for ad, mask in alt:
        kod, u = pd.factorize(bilgi.route_id[mask])
        R = len(u)
        W = np.random.default_rng(SEED).multinomial(R, np.full(R, 1 / R), size=N_BOOT).astype(float)
        payda = W @ np.bincount(kod, minlength=R)
        def boot(v):
            return W @ np.bincount(kod, weights=v, minlength=R) / payda
        for y, m in per.items():
            r = dict(kume=ad, yontem=y, n_kn=int(mask.sum()), n_rota=R)
            for k in METRIK:
                v = m[k][mask].to_numpy()
                r[k] = v.mean(); r[f'{k}_ga_alt'], r[f'{k}_ga_ust'] = np.percentile(boot(v), [2.5, 97.5])
            b = per['B2'].hit1[mask].mean()
            r['hata_azalmasi_b2'] = 1 - (1 - r['hit1']) / (1 - b)
            rows.append(r)
        for x, y in FARKLAR:
            r = dict(kume=ad, yontem=f'{x} − {y}', n_kn=int(mask.sum()), n_rota=R)
            for k in METRIK:
                v = (per[x][k] - per[y][k])[mask].to_numpy()
                r[k] = v.mean(); r[f'{k}_ga_alt'], r[f'{k}_ga_ust'] = np.percentile(boot(v), [2.5, 97.5])
            rows.append(r)
    return pd.DataFrame(rows)


def ayarlar(d, prova):
    """08'in seçtiği ayarlar; prova=True ise arama bitmeden kodu denemek için geçici ayarlar."""
    if prova:
        x = dict(b08.XGB_BASE, max_depth=6, scale_pos_weight=1.0, n_estimators=150)
        x.pop('early_stopping_rounds')
        return {'RF': b08.RF_GRID[0], 'XGB': x, 'LR': None, 'MLP': None}
    ayar = {}
    for dosya, kinds in [('hp_en_iyi.json', ['RF', 'XGB']), ('hp_en_iyi_ek.json', ['LR', 'MLP'])]:
        if not (d / dosya).exists():
            raise SystemExit(f'{dosya} yok: {", ".join(kinds)} ayarları hazır değil, test seti açılmadı.')
        hp = json.loads((d / dosya).read_text(encoding='utf-8'))
        assert hp['meta']['features'] == FEATURES, f'{dosya}: arama farklı özellik listesiyle yapılmış'
        ayar.update({k: hp[k]['params'] for k in kinds})
    importlib.import_module('11_ek_modeller')         # eksikse test verisi yüklenmeden dur
    return ayar


def gecici_model(kind):
    """Yalnız prova: LR ve MLP'nin aranmış ayarları gelmeden kodu denemek için."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    son = (LogisticRegression(max_iter=500) if kind == 'LR' else
           MLPClassifier((32,), batch_size=2048, max_iter=8, random_state=SEED))
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), son)


def egit(kind, p, X, y):
    if kind == 'RF':
        return b08.make_model('RF', p, None).fit(X, y)
    if kind == 'XGB':
        return XGBClassifier(**p, n_jobs=-1, random_state=SEED).fit(X, y)
    if p is None:
        return gecici_model(kind).fit(X, y)
    return importlib.import_module('11_ek_modeller').model_yap(kind, p).fit(X, y)


def dogrulama_bol(tr):
    """Eğitim rotalarını %85/%15 böler (rota bazlı). 10_onem.py de aynı bölmeyi kullanır."""
    i, j = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(tr, groups=tr.route_id))
    return tr.iloc[i], tr.iloc[j].reset_index(drop=True)


def tahmin_uret(d, testi_ac, ayar):
    tr = load(d, 'train')
    if testi_ac:
        te = load(d, 'test')
    else:
        tr, te = dogrulama_bol(tr)
    tr = tr[tr.keep_b]
    assert not set(tr.route_id) & set(te.route_id)
    print(f'Eğitim {tr.route_id.nunique()} rota, sınama {te.route_id.nunique()} rota, test seti açık: {testi_ac}', flush=True)
    X, y = tr[FEATURES].to_numpy(np.float32), tr.label.to_numpy()
    t = te[['dp_id', 'route_id', 'candidate_zone', 'label', 'keep_a', 'keep_b', 'visited', 'progress', 'tt_min_rem']].copy()
    # Bütün skorlarda küçük = iyi
    t['skor_B2'] = te.tt_min_rem.to_numpy(float)
    t['skor_B3'] = b3_skoru(te)
    for kind in MODELLER:
        s = egit(kind, ayar[kind], X, y).predict_proba(te[FEATURES].to_numpy(np.float32))[:, 1]
        assert np.isfinite(s).all(), f'{kind}: geçersiz olasılık'
        t[f'skor_{kind}'] = -s
        print(f'{kind} bitti', flush=True)
    return t


def kn_bilgisi(d, t):
    g = t.groupby('dp_id')
    b = g.agg(route_id=('route_id', 'first'), keep_a=('keep_a', 'first'), keep_b=('keep_b', 'first'),
              n_rem=('label', 'size'), progress=('progress', 'first'))
    b['geri'] = t[t.label == 1].set_index('dp_id').visited.astype(bool)
    s = t.sort_values(['dp_id', 'tt_min_rem'])
    sira = s.groupby('dp_id').cumcount()
    ilk, iki = (s[sira == k].set_index('dp_id').tt_min_rem for k in (0, 1))
    b['fark'] = iki.reindex(b.index) - ilk            # tek seçenekte NaN: farka göre gruplara girmez
    st = pd.read_parquet(d / 'stops.parquet', columns=['route_id', 'station_code', 'stop_type'])
    st = st[st.stop_type == 'Dropoff'].groupby('route_id').agg(n_durak=('stop_type', 'size'), station_code=('station_code', 'first'))
    return b.join(st, on='route_id')


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--testi-ac', action='store_true'); g.add_argument('--prova-ayar', action='store_true')
    a = ap.parse_args()
    d = out_dir(None)
    ad = 'karsilastirma_test' if a.testi_ac else 'karsilastirma_prova'
    ptah = d / f'{ad}_tahminler.parquet'
    if a.testi_ac and ptah.exists():
        print(f'{ptah.name} zaten var: test seti bir kez açıldı. Tablolar kayıtlı tahminlerden üretiliyor.')
        t = pd.read_parquet(ptah)
    else:
        ayar = ayarlar(d, a.prova_ayar)
        print('Ayarlar:', json.dumps(ayar, ensure_ascii=False), flush=True)
        t = tahmin_uret(d, a.testi_ac, ayar)
        t.to_parquet(ptah, index=False)               # metriklerden önce kaydet
        (d / f'{ad}_ayarlar.json').write_text(json.dumps(ayar, ensure_ascii=False, indent=2), encoding='utf-8', newline='\n')
    bilgi = kn_bilgisi(d, t)
    per = {'Rastgele': b08.evaluate(t, np.zeros(len(t)))}
    per.update({k: b08.evaluate(t, t[f'skor_{k}'].to_numpy()) for k in ['B2', 'B3'] + MODELLER})
    per = {k: v.reindex(bilgi.index) for k, v in per.items()}
    for sonek, gruplar in [('', ana_gruplar(bilgi)), ('_altgrup', alt_gruplar(bilgi))]:
        tb = tablo(per, bilgi, gruplar)
        tb.to_csv(d / f'{ad}{sonek}.csv', index=False, encoding='utf-8', float_format='%.4f', lineterminator='\n')
        for ku, s in tb.groupby('kume', sort=False):
            print(f'\n{ku}: {s.n_kn.iat[0]} KN, {s.n_rota.iat[0]} rota')
            for r in s.itertuples():
                print(f'  {r.yontem:<10}' + ''.join(f'{k} {getattr(r, k):.3f} [{getattr(r, k + "_ga_alt"):.3f}, {getattr(r, k + "_ga_ust"):.3f}]  ' for k in METRIK))


if __name__ == '__main__':
    main()
