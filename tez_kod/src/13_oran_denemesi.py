"""13: Bölme oranı duyarlılık denemesi (70/30, 75/25, 80/20). YALNIZ kilitli bölmenin EĞİTİM rotaları.

Kilitli test rotaları okunmaz; ana bölme (split.parquet) değişmez. Ayarlar hp_en_iyi*.json'dan aynen alınır, arama yok.
Bölme: rota bazlı, istasyona göre tabakalı, iç içe. Her seed'de istasyon içindeki rotalar bir kez karıştırılır;
oran r'de ilk %r eğitim, kalanı sınama olur. Böylece 70'in eğitimi 80'in eğitiminin alt kümesidir ve
80'in sınama rotaları 70'in sınamasında da vardır: aynı rotalarda eşleştirilmiş karşılaştırma yapılabilir.
Çıktı: oran_skorlar/{seed}_{oran}_{yöntem}.npy: bütün satırların skoru (küçük = iyi), eğitim satırları dahil
(eğitim-sınama farkı aşırı öğrenme kontrolü için). Bitenler atlanır, aynı komutla devam eder.
Çalıştırma: python tez_kod/src/13_oran_denemesi.py  (kesilirse *.talep dosyalarını sil, yeniden başlat)
Linux'ta 4 çekirdeği iyi kullanmak için: her çekirdeğe bir süreç, taskset -c 0..3
"""
import importlib
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from ortak import out_dir

k09 = importlib.import_module('09_karsilastirma')
FEATURES = k09.FEATURES
SEEDLER = [1, 2, 3, 4, 5]
ORANLAR = [80, 70, 75]


def kesir(d, seed):
    """Eğitim rotası -> istasyon içi karışık sıranın 0-1 arası konumu."""
    s = pd.read_parquet(d / 'split.parquet')
    s = s[s.split == 'train'].sort_values('route_id').reset_index(drop=True)
    s['u'] = np.random.default_rng(seed).random(len(s))
    g = s.groupby('station_code').u
    return pd.Series(((g.rank(method='first') - 0.5) / g.transform('size')).to_numpy(), index=s.route_id)


def yukle(d):
    f = k09.load(d, 'train')
    return f[f.keep_b].reset_index(drop=True)


def calis(kind, s, r, X, y, qs, p, out):
    yol = out / f'{s}_{r}_{kind}.npy'
    if yol.exists():
        return
    t0 = time.time()
    tr = qs < r / 100
    m = k09.egit(kind, p, X[tr], y[tr])
    skor = -m.predict_proba(X)[:, 1]
    assert np.isfinite(skor).all()
    gecici = out / f'gecici_{yol.name}'
    np.save(gecici, skor)
    gecici.rename(yol)
    print(f'{kind} seed {s} oran {r}: {time.time() - t0:.0f} sn', flush=True)


def tek(*a):
    with threadpool_limits(1):
        calis(*a)


def main():
    d = out_dir(None)
    out = d / 'oran_skorlar'
    out.mkdir(exist_ok=True)
    ayar = k09.ayarlar(d, False)
    f = yukle(d)
    X, y = f[FEATURES].to_numpy(np.float32), f.label.to_numpy()
    for s in SEEDLER:                     # bir rotanın bütün satırları aynı tarafta
        assert kesir(d, s).index.is_unique
    q = {s: f.route_id.map(kesir(d, s)).to_numpy() for s in SEEDLER}

    Parallel(n_jobs=4)(delayed(tek)(k, s, r, X, y, q[s], ayar[k], out) for r in ORANLAR for s in SEEDLER for k in ['LR', 'MLP'])
    # RF ve XGB: aynı script birden çok süreçte çalışabilir; her iş talep dosyasıyla bir sürece verilir
    for s in SEEDLER:
        for r in ORANLAR:
            for k in ['RF', 'XGB']:
                try:
                    (out / f'{s}_{r}_{k}.talep').touch(exist_ok=False)
                except FileExistsError:
                    continue
                calis(k, s, r, X, y, q[s], ayar[k], out)
    print('BİTTİ', flush=True)


if __name__ == '__main__':
    main()
