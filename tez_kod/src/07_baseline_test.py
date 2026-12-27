"""07: Kilitli TEST setinde baseline → baseline_test_sonuclari.csv (nihai tablonun referansı).

05_baseline.py ile aynı metrik/eşitlik/bootstrap mantığı (fonksiyonlar oradan alınır), yalnız
split.parquet'teki test rotaları. Ana: B2 + Rastgele (kalan), küme cand_n_remaining > 0.
Referans: B1 + Rastgele (tümü), tam aday kümesi.
Filtre: (b) lokal ana, (a) rota bazlı sağlamlık. Geçiş: tümü / geri dönüş / geri dönüş değil /
tek seçenek hariç (kalan aday > 1; ek satır).
Çalıştırma: python tez_kod/src/07_baseline_test.py [--limit N]
"""
import importlib
import time

import numpy as np
import pandas as pd

from ortak import parse_args, out_dir, SEED

b05 = importlib.import_module('05_baseline')


def main():
    args = parse_args(__doc__)
    t0 = time.time()
    d = out_dir(args.limit)
    split = pd.read_parquet(d / 'split.parquet')
    test_routes = set(split.loc[split.split == 'test', 'route_id'])
    f = pd.read_parquet(d / 'features.parquet', columns=['dp_id', 'route_id', 'label', 'keep_a', 'keep_b',
                                                         'tt_min', 'tt_min_rem', 'cand_n_remaining'])
    f = f[f.route_id.isin(test_routes)]
    dec = pd.read_parquet(d / 'decisions.parquet', columns=['dp_id', 'route_id', 'positive_visited', 'labelable'])
    dec = dec[dec.labelable & dec.route_id.isin(test_routes)].set_index('dp_id')

    main_set = f[f.cand_n_remaining > 0]
    assert main_set['tt_min_rem'].notna().all()
    assert (f.loc[f.label == 1, 'cand_n_remaining'] > 0).all()
    per_dp = {'B2': b05.ranked(main_set, 'tt_min_rem'), 'B1': b05.ranked(f, 'tt_min')}
    n_rem = main_set.groupby('dp_id').size(); n_all = f.groupby('dp_id').size()
    per_dp['Rastgele (kalan)'] = (n_rem * 0, n_rem)
    per_dp['Rastgele (tümü)'] = (n_all * 0, n_all)
    kume = {'B2': 'ana (kalan>0)', 'Rastgele (kalan)': 'ana (kalan>0)', 'B1': 'tam (referans)',
            'Rastgele (tümü)': 'tam (referans)'}

    dps = dec.join(f.groupby('dp_id').agg(keep_a=('keep_a', 'first'), keep_b=('keep_b', 'first')), how='inner')
    dps['n_rem'] = n_rem
    for meth, (s, t) in per_dp.items():
        for k, v in b05.expected_metrics(s.reindex(dps.index).to_numpy(), t.reindex(dps.index).to_numpy()).items():
            dps[f'{meth}|{k}'] = v

    rng = np.random.default_rng(SEED)
    rows = []
    for filt, fcol in [('(b) lokal — ana', 'keep_b'), ('(a) rota bazlı — sağlamlık', 'keep_a')]:
        base = dps[dps[fcol]]
        pv = base.positive_visited.astype(bool)
        for gname, gm in [('tümü', slice(None)), ('geri dönüş', pv), ('geri dönüş değil', ~pv),
                          ('tek seçenek hariç', base.n_rem > 1)]:
            sub = base.loc[gm]
            for meth in per_dp:
                pdp = {k: sub[f'{meth}|{k}'].to_numpy() for k in ['hit1', 'hit3', 'mrr']}
                bs = b05.bootstrap(pdp, sub['route_id'].to_numpy(), rng)
                rows.append(dict(filtre=filt, gecis=gname, yontem=meth, aday_kumesi=kume[meth],
                                 n_kn=len(sub), n_rota=sub.route_id.nunique(),
                                 **{f'{k}{suf}': bs[k][i] for k in ['hit1', 'hit3', 'mrr']
                                    for i, suf in enumerate(['', '_ga_alt', '_ga_ust'])}))
    res = pd.DataFrame(rows)
    out = d / 'baseline_test_sonuclari.csv'
    res.to_csv(out, index=False, encoding='utf-8', float_format='%.4f')

    def fmt(r, k):
        return f'{r[k]:.3f} [{r[k + "_ga_alt"]:.3f}–{r[k + "_ga_ust"]:.3f}]'
    for filt in res.filtre.unique():
        print(f'\n=== TEST — {filt} ===')
        for g in res.gecis.unique():
            sub = res[(res.filtre == filt) & (res.gecis == g)]
            print(f'-- {g}: {sub.n_kn.iat[0]} karar noktası, {sub.n_rota.iat[0]} rota')
            for _, r in sub.iterrows():
                print(f'   {r.yontem:<18}{r.aday_kumesi:<16}{fmt(r, "hit1"):<24}{fmt(r, "hit3"):<24}{fmt(r, "mrr")}')
    print(f'\nYazıldı: {out} ({len(res)} satır) — {time.time() - t0:.1f} sn (bootstrap {b05.N_BOOT}, seed {SEED})')


if __name__ == '__main__':
    main()
