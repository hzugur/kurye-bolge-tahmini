"""05: features.parquet → baseline Hit@1 / Hit@3 / MRR (+ rota düzeyinde bootstrap %95 GA).

Ana küme   : cand_n_remaining > 0 adaylar (kalan durağı olan zone'lar arasından sonraki zone).
  B2         en küçük tt_min_rem (ANA baseline)
  Rastgele   1/kalan aday sayısı (beklenen değer, analitik)
Referans   : tam aday kümesi
  B1         en küçük tt_min
  Rastgele   1/tüm aday sayısı
Eşitlik    : skor eşitse rastgele eşitlik bozmanın BEKLENEN değeri alınır (deterministik).
  pozitiften kesin iyi s aday, pozitifle eşit t aday (pozitif dahil) → Hit@k = clip((k−s)/t, 0, 1),
  MRR = (H(s+t) − H(s)) / t   (H = harmonik sayı)
Filtre     : (b) lokal = ana analiz, (a) rota bazlı = sağlamlık kontrolü.
Geçiş tipi : tümü / geri dönüş (pozitif aday visited=1) / geri dönüş değil.
NOT: Baseline'ın eğitilen parametresi yoktur; burada tüm etiketlenebilir veride hesaplanır. Modellerle
nihai karşılaştırma rota bazlı kilitli test setinde ayrıca yapılacaktır.
Çalıştırma: python tez_kod/src/05_baseline.py [--limit N]
"""
import time

import numpy as np
import pandas as pd

from ortak import parse_args, out_dir, SEED

N_BOOT = 1000
H = np.r_[0.0, np.cumsum(1.0 / np.arange(1, 200))]  # H[n] = 1 + 1/2 + ... + 1/n


def expected_metrics(s, t):
    s = np.asarray(s, float); t = np.asarray(t, float)
    return dict(hit1=np.clip((1 - s) / t, 0, 1), hit3=np.clip((3 - s) / t, 0, 1),
                mrr=(H[(s + t).astype(int)] - H[s.astype(int)]) / t)


def ranked(df, score):
    """Her karar noktası için pozitifin önündeki kesin iyi (s) ve eşit (t) aday sayısı."""
    ps = df.loc[df.label == 1].set_index('dp_id')[score]
    p = df['dp_id'].map(ps).to_numpy()
    sc = df[score].to_numpy()
    tmp = pd.DataFrame({'dp_id': df['dp_id'].to_numpy(), 'lt': sc < p, 'eq': sc == p})
    g = tmp.groupby('dp_id')[['lt', 'eq']].sum()
    return g['lt'], g['eq']


def bootstrap(per_dp, routes, rng):
    """Rota düzeyinde bootstrap: rotalar yerine koyarak örneklenir, metrik = KN ortalaması."""
    codes, uniq = pd.factorize(routes)
    R = len(uniq)
    cnt = np.bincount(codes, minlength=R).astype(float)
    W = rng.multinomial(R, np.full(R, 1 / R), size=N_BOOT).astype(float)
    out = {}
    for k, v in per_dp.items():
        sums = np.bincount(codes, weights=v, minlength=R)
        est = (W @ sums) / (W @ cnt)
        out[k] = (float(v.mean()), *np.percentile(est, [2.5, 97.5]))
    return out


def main():
    args = parse_args(__doc__)
    t0 = time.time()
    d = out_dir(args.limit)
    f = pd.read_parquet(d / 'features.parquet', columns=['dp_id', 'route_id', 'label', 'keep_a', 'keep_b',
                                                         'tt_min', 'tt_min_rem', 'cand_n_remaining'])
    dec = pd.read_parquet(d / 'decisions.parquet', columns=['dp_id', 'positive_visited', 'labelable'])
    dec = dec[dec.labelable].set_index('dp_id')

    # Doğrulama: hiçbir pozitif tamamen teslim edilmiş zone'a gitmiyor
    for name, m in [('tümü', slice(None)), ('(a)', f.keep_a), ('(b)', f.keep_b)]:
        pos = f.loc[m][f.loc[m].label == 1]
        assert (pos.cand_n_remaining > 0).all(), f'{name}: cand_n_remaining=0 olan pozitif var'
        print(f'assert {name}: {len(pos)} pozitifin hepsinde cand_n_remaining > 0 ✓')

    main_set = f[f.cand_n_remaining > 0]
    # B2'nin skoru ana kümede her zaman tanımlı olmalı
    assert main_set['tt_min_rem'].notna().all()
    per_dp = {}
    s, t = ranked(main_set, 'tt_min_rem'); per_dp['B2'] = (s, t)
    s, t = ranked(f, 'tt_min'); per_dp['B1'] = (s, t)
    n_rem = main_set.groupby('dp_id').size(); n_all = f.groupby('dp_id').size()
    per_dp['Rastgele (kalan)'] = (n_rem * 0, n_rem)
    per_dp['Rastgele (tümü)'] = (n_all * 0, n_all)
    kume = {'B2': 'ana (kalan>0)', 'Rastgele (kalan)': 'ana (kalan>0)', 'B1': 'tam (referans)',
            'Rastgele (tümü)': 'tam (referans)'}

    dps = dec.join(f.groupby('dp_id').agg(route_id=('route_id', 'first'), keep_a=('keep_a', 'first'),
                                          keep_b=('keep_b', 'first')), how='inner')
    dps['n_rem'] = n_rem; dps['n_all'] = n_all
    for meth, (s, t) in per_dp.items():
        m = expected_metrics(s.reindex(dps.index).to_numpy(), t.reindex(dps.index).to_numpy())
        for k, v in m.items():
            dps[f'{meth}|{k}'] = v
    # Eşitlik sıklığı (bilgi)
    tie_b2 = (per_dp['B2'][1] > 1).reindex(dps.index); tie_b1 = (per_dp['B1'][1] > 1).reindex(dps.index)

    rng = np.random.default_rng(SEED)
    rows = []
    for filt, fcol in [('(b) lokal — ana', 'keep_b'), ('(a) rota bazlı — sağlamlık', 'keep_a')]:
        base = dps[dps[fcol]]
        for gname, gm in [('tümü', slice(None)), ('geri dönüş', base.positive_visited.astype(bool)),
                          ('geri dönüş değil', ~base.positive_visited.astype(bool))]:
            sub = base.loc[gm]
            for meth in per_dp:
                pdp = {k: sub[f'{meth}|{k}'].to_numpy() for k in ['hit1', 'hit3', 'mrr']}
                bs = bootstrap(pdp, sub['route_id'].to_numpy(), rng)
                rows.append(dict(filtre=filt, gecis=gname, yontem=meth, aday_kumesi=kume[meth],
                                 n_kn=len(sub), n_rota=sub.route_id.nunique(),
                                 **{f'{k}{suf}': bs[k][i] for k in ['hit1', 'hit3', 'mrr']
                                    for i, suf in enumerate(['', '_ga_alt', '_ga_ust'])}))
    res = pd.DataFrame(rows)
    out = d / 'baseline_sonuclari.csv'
    res.to_csv(out, index=False, encoding='utf-8', float_format='%.4f')

    # ---------- Ekran ----------
    def fmt(r, k):
        return f'{r[k]:.3f} [{r[k + "_ga_alt"]:.3f}–{r[k + "_ga_ust"]:.3f}]'
    for filt in res.filtre.unique():
        print(f'\n=== {filt} ===')
        for g in ['tümü', 'geri dönüş', 'geri dönüş değil']:
            sub = res[(res.filtre == filt) & (res.gecis == g)]
            print(f'-- {g}: {sub.n_kn.iat[0]} karar noktası, {sub.n_rota.iat[0]} rota')
            print(f'   {"yöntem":<18}{"küme":<16}{"Hit@1 [%95 GA]":<24}{"Hit@3 [%95 GA]":<24}{"MRR [%95 GA]"}')
            for _, r in sub.iterrows():
                print(f'   {r.yontem:<18}{r.aday_kumesi:<16}{fmt(r, "hit1"):<24}{fmt(r, "hit3"):<24}{fmt(r, "mrr")}')

    print('\nAna kümede karar noktası başına kalan aday sayısı (n_rem) ve tam küme (n_all):')
    for filt, fcol in [('(b)', 'keep_b'), ('(a)', 'keep_a')]:
        b = dps[dps[fcol]]
        for col in ['n_rem', 'n_all']:
            x = b[col]
            print(f'   {filt} {col}: min {x.min()}, p25 {x.quantile(.25):g}, medyan {x.median():g}, ortalama {x.mean():.2f}, '
                  f'p75 {x.quantile(.75):g}, max {x.max()} | n_rem=1 (tek seçenek) KN: {int((b.n_rem == 1).sum())}'
                  if col == 'n_rem' else
                  f'   {filt} {col}: min {x.min()}, medyan {x.median():g}, ortalama {x.mean():.2f}, max {x.max()}')
    b = dps[dps.keep_b]
    print(f'\nEşitlik (b): pozitif başka adayla aynı skoru paylaşıyor — B2 {tie_b2[b.index].mean():.2%}, '
          f'B1 {tie_b1[b.index].mean():.2%} KN')
    print(f'\nYazıldı: {out} ({len(res)} satır) — {time.time()-t0:.1f} sn (bootstrap {N_BOOT}, seed {SEED})')


if __name__ == '__main__':
    main()
