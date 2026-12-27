"""10: Permütasyon önemi (RF, XGB, LR, MLP) + XGB gain. YALNIZ EĞİTİM rotaları, test setini yüklemez.

Modeller eğitim rotalarının %85'inde kurulur, önem kalan %15'te ölçülür (09 ile aynı bölme, (b), kalan > 0).
Önem = özellik karıştırılınca Hit@1 düşüşü, TEKRAR kez ortalama ve standart sapma. Aday düzeyindeki özellik
satırlar arasında, karar düzeyindeki özellik karar noktaları arasında karıştırılır. İlişkili özellikler tek tek
karıştırılınca birbirini yedeklediği için gruplar da topluca karıştırılır.
Çıktı: onem.csv (--prova-ayar ile onem_prova.csv). Yer: tez_kod/src/.
Çalıştırma: python tez_kod/src/10_onem.py [--prova-ayar] [--tekrar 5]
"""
import argparse
import importlib

import numpy as np
import pandas as pd

from ortak import out_dir, SEED, TEZ_KOD

b08 = importlib.import_module('08_hiperparametre')
k09 = importlib.import_module('09_karsilastirma')
F = b08.FEATURES
GRUPLAR = {
    'bölge kodu': [f for f in F if f.startswith('zid_')],
    'süre': [f for f in F if f.startswith('tt_')],
    'mesafe': ['geo_dist_km', 'depot_dist_km'],
    'durak sayısı ve ziyaret': ['visited', 'cand_n_stops', 'cand_n_remaining'],
    'rota durumu': ['progress', 'n_unvisited_zones', 'n_candidates'],
}
assert sorted(sum(GRUPLAR.values(), [])) == sorted(F)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prova-ayar', action='store_true'); ap.add_argument('--tekrar', type=int, default=5)
    a = ap.parse_args()
    d = out_dir(None)
    ayar = k09.ayarlar(d, a.prova_ayar)
    tr = k09.load(d, 'train')
    tr = tr[tr.keep_b].reset_index(drop=True)
    tr, va = k09.dogrulama_bol(tr)
    X, y, V = tr[F].to_numpy(np.float32), tr.label.to_numpy(), va[F].to_numpy(np.float32)
    kn, ilk = np.unique(va.dp_id.to_numpy(), return_inverse=True)
    bas = np.unique(ilk, return_index=True)[1]
    duzey = pd.read_csv(TEZ_KOD / 'outputs' / 'ozellik_tablosu.csv', encoding='utf-8').set_index('ozellik').duzey
    isler = [('özellik', f, [f]) for f in F] + [('grup', g, c) for g, c in GRUPLAR.items()]
    rows = []
    for kind in k09.MODELLER:
        m = k09.egit(kind, ayar[kind], X, y)
        def hit(Z):
            return b08.evaluate(va, -m.predict_proba(Z)[:, 1]).hit1.mean()
        taban = hit(V)
        gain = m.get_booster().get_score(importance_type='gain') if kind == 'XGB' else {}
        for tur, ad, cols in isler:
            rng = np.random.default_rng(SEED)
            fark = []
            for _ in range(a.tekrar):
                Z = V.copy()
                satir, karar = rng.permutation(len(V)), bas[rng.permutation(len(kn))][ilk]
                for c in cols:
                    j = F.index(c)
                    Z[:, j] = V[karar if duzey[c] == 'karar' else satir, j]
                fark.append(taban - hit(Z))
            rows.append(dict(model=kind, tur=tur, ad=ad, taban_hit1=taban, dusus=np.mean(fark), dusus_std=np.std(fark),
                             tekrar=a.tekrar, xgb_gain=gain.get(f'f{F.index(ad)}') if tur == 'özellik' else None))
        print(f'{kind} bitti, taban Hit@1 {taban:.4f}', flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(d / ('onem_prova.csv' if a.prova_ayar else 'onem.csv'), index=False, encoding='utf-8', float_format='%.5f', lineterminator='\n')
    for (mo, tu), s in t.groupby(['model', 'tur'], sort=False):
        print(f'\n{mo} / {tu}\n' + s.sort_values('dusus', ascending=False)[['ad', 'dusus', 'dusus_std', 'xgb_gain']].head(8).to_string(index=False))


if __name__ == '__main__':
    main()
