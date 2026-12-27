"""05'in analitik metriklerini bağımsız simülasyonla doğrular (salt okunur): adaylar skora göre, eşitlik
rastgele bozularak gerçekten sıralanır; pozitifin sırasından Hit@1/Hit@3/MRR hesaplanır (REPS tekrar ortalaması).
Rastgele baseline: skor yerine tamamen rastgele sıra.
Çalıştırma: python tez_kod/tests/baseline_simulasyon_05.py [--limit N]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ortak import parse_args, out_dir, SEED

REPS = 5
args = parse_args(__doc__)
d = out_dir(args.limit)
f = pd.read_parquet(d / 'features.parquet', columns=['dp_id', 'label', 'keep_b', 'tt_min', 'tt_min_rem', 'cand_n_remaining'])
f = f[f.keep_b]
rng = np.random.default_rng(SEED)
ref = pd.read_csv(d / 'baseline_sonuclari.csv', encoding='utf-8')
ref = ref[(ref.filtre.str.startswith('(b)')) & (ref.gecis == 'tümü')].set_index('yontem')


def sim(df, score):
    res = []
    for _ in range(REPS):
        x = df[['dp_id', 'label']].copy()
        x['s'] = df[score].to_numpy() if score else 0.0
        x['tb'] = rng.random(len(x))
        x = x.sort_values(['dp_id', 's', 'tb'])
        x['rank'] = x.groupby('dp_id').cumcount() + 1
        r = x.loc[x.label == 1, 'rank'].to_numpy()
        res.append([(r <= 1).mean(), (r <= 3).mean(), (1 / r).mean()])
    return np.mean(res, axis=0)


for name, df, score in [('B2', f[f.cand_n_remaining > 0], 'tt_min_rem'), ('B1', f, 'tt_min'),
                        ('Rastgele (kalan)', f[f.cand_n_remaining > 0], None), ('Rastgele (tümü)', f, None)]:
    h1, h3, mrr = sim(df, score)
    r = ref.loc[name]
    print(f'{name:<17} simülasyon Hit@1 {h1:.4f} Hit@3 {h3:.4f} MRR {mrr:.4f} | 05 analitik '
          f'{r.hit1:.4f} {r.hit3:.4f} {r.mrr:.4f} | maks fark {max(abs(h1 - r.hit1), abs(h3 - r.hit3), abs(mrr - r.mrr)):.4f}')
