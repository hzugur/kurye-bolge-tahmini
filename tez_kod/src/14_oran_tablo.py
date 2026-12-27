"""14: 13_oran_denemesi.py skorlarından tablolar. Model çalıştırmaz.
Çıktı: oran_seed.csv (seed bazında), oran_ozet.csv (ortalama, seed std), oran_eslesik.csv (aynı rotalarda farklar)."""
import importlib

import numpy as np
import pandas as pd

from ortak import out_dir

k13 = importlib.import_module('13_oran_denemesi')
k09 = k13.k09
M = k09.METRIK
YONTEM = ['B2', 'B3'] + k09.MODELLER


def main():
    d = out_dir(None)
    f = k13.yukle(d)
    rota = f.groupby('dp_id').route_id.first()
    oranlar = sorted(k13.ORANLAR)
    var = lambda s: all((d / 'oran_skorlar' / f'{s}_{r}_{k}.npy').exists() for r in oranlar for k in k09.MODELLER)
    seedler = [s for s in k13.SEEDLER if var(s)]
    sabit = {'B2': k09.b08.evaluate(f, f.tt_min_rem.to_numpy(float)), 'B3': k09.b08.evaluate(f, k09.b3_skoru(f))}
    rows, es = [], []
    for s in seedler:
        u = rota.map(k13.kesir(d, s))
        ortak = u >= 0.80                       # 80'in sınama rotaları: üç oranın hiçbirinde eğitimde yok
        per = {}
        for r in oranlar:
            for y in YONTEM:
                m = sabit[y] if y in sabit else k09.b08.evaluate(f, np.load(d / 'oran_skorlar' / f'{s}_{r}_{y}.npy'))
                m = per[r, y] = m.reindex(rota.index)
                for kisim, mask in [('egitim', u < r / 100), ('sinama', u >= r / 100), ('ortak', ortak)]:
                    rows.append(dict(seed=s, oran=r, yontem=y, kisim=kisim, n_rota=rota[mask].nunique(),
                                     n_kn=int(mask.sum()), **m[mask].mean()))
        for y in k09.MODELLER:
            for r in oranlar[:-1]:
                es.append(dict(seed=s, yontem=y, fark=f'80 - {r}', **(per[80, y] - per[r, y])[ortak].mean()))
    t, e = pd.DataFrame(rows), pd.DataFrame(es)
    oz = t.groupby(['kisim', 'oran', 'yontem'], sort=False)[M].agg(['mean', 'std'])
    oz.columns = ['_'.join(c) for c in oz.columns]
    for ad, x in [('oran_seed', t), ('oran_ozet', oz.reset_index()), ('oran_eslesik', e)]:
        x.to_csv(d / f'{ad}.csv', index=False, encoding='utf-8', float_format='%.5f', lineterminator='\n')
    print('Tamamlanan seedler:', seedler)
    print(t[t.yontem == 'B2'].groupby(['kisim', 'oran'])[['n_rota', 'n_kn']].mean())
    for m in M:
        print(m, '\n', t.pivot_table(index=['kisim', 'oran'], columns='yontem', values=m)[YONTEM].round(4))
    print('seed std hit1\n', t.pivot_table(index=['kisim', 'oran'], columns='yontem', values='hit1', aggfunc='std')[YONTEM].round(4))
    print('Aynı rotalarda fark (ort, min, max)\n', e.groupby(['yontem', 'fark'], sort=False)[M].agg(['mean', 'min', 'max']).round(4).to_string())
    sn = t[t.kisim == 'sinama'].pivot_table(index=['oran', 'seed'], columns='yontem', values='hit1')[YONTEM]
    print('Sıralama (Hit@1)\n', sn.apply(lambda x: ' > '.join(x.sort_values(ascending=False).index), axis=1).to_string())
    for a, b in [('XGB', 'RF'), ('XGB', 'MLP'), ('LR', 'B3'), ('XGB', 'B2'), ('XGB', 'B3')]:
        print(a, '-', b, (sn[a] - sn[b]).groupby('oran').agg(['mean', 'min', 'max']).round(4).to_dict('index'))


if __name__ == '__main__':
    main()
