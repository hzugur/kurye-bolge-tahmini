"""08: RF ve XGBoost hiperparametre araması — YALNIZ EĞİTİM rotaları, GroupKFold (route_id, 5 kat).

Veri    : features.parquet ∩ keep_b ∩ cand_n_remaining > 0 ∩ split == train (test rotası girerse assert).
Model   : aday bazında ikili sınıflandırıcı; KN içinde olasılığa göre sıralama.
Metrik  : Hit@1 (seçim ölçütü), Hit@3, MRR — 05'teki beklenen-değer eşitlik yöntemiyle (skor = −olasılık).
Kat     : GroupKFold(5, shuffle=True, random_state=SEED), grup = route_id. Aynı katlarda B2 de raporlanır.
XGB     : n_estimators üst sınır 2000, erken durdurma (50 tur, logloss) kat dışı kısımda; nihai tur
          sayısı = katların best_iteration ortalaması. (Erken durdurma CV skorunu hafif iyimser yapar;
          tüm XGB ayarları için aynı.)
Kayıt   : hp_cv_katlar.csv (ayar × kat), hp_cv_ozet.csv (ayar ortalaması), hp_en_iyi.json.
Devam    : her fit hp_cv_katlar_parca.csv'ye eklenir; kesilirse aynı komutla yeniden başlat, bitenler atlanır.
Çalıştırma: python tez_kod/src/08_hiperparametre.py [--probe]   (--probe: her modelden ilk ayar, ilk kat)
"""
import argparse
import importlib
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from ortak import out_dir, SEED, memory_mb, TEZ_KOD

b05 = importlib.import_module('05_baseline')

FEATURES = pd.read_csv(TEZ_KOD / 'outputs' / 'ozellik_tablosu.csv', encoding='utf-8')['ozellik'].tolist()
assert len(FEATURES) == 23
N_FOLDS = 5

# Izgara laptop süresine göre küçültüldü (probe: RF 300 ağaç ~92 sn/kat, XGB lr 0,05 ~45 sn/kat).
RF_GRID = [dict(n_estimators=200, max_features=mf, min_samples_leaf=msl, max_samples=0.5)
           for mf, msl in itertools.product(['sqrt', 0.5], [10, 50])]
XGB_BASE = dict(n_estimators=2000, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=10, tree_method='hist', eval_metric='logloss', early_stopping_rounds=50)
XGB_GRID = [dict(max_depth=md, scale_pos_weight=spw)
            for md, spw in itertools.product([4, 6, 8], [1.0, 'oran'])]


def load_train(d):
    cols = ['dp_id', 'route_id', 'label', 'keep_b', 'cand_n_remaining'] + [c for c in FEATURES if c != 'cand_n_remaining']
    f = pd.read_parquet(d / 'features.parquet', columns=cols)
    split = pd.read_parquet(d / 'split.parquet')
    train_routes = set(split.loc[split.split == 'train', 'route_id'])
    f = f[f.keep_b & (f.cand_n_remaining > 0) & f.route_id.isin(train_routes)].reset_index(drop=True)
    assert not set(f.route_id) & set(split.loc[split.split == 'test', 'route_id'])
    assert (f.groupby('dp_id').label.sum() == 1).all()
    return f


def evaluate(df, score):
    """df: dp_id, label (+ route_id). score: küçük = iyi. Döner: KN bazında hit1/hit3/mrr (dp_id indeksli)."""
    tmp = df[['dp_id', 'label']].copy()
    tmp['score'] = score
    s, t = b05.ranked(tmp, 'score')
    return pd.DataFrame(b05.expected_metrics(s.to_numpy(), t.to_numpy()), index=s.index)


def make_model(kind, p, pos_ratio):
    if kind == 'RF':
        return RandomForestClassifier(**p, n_jobs=-1, random_state=SEED)
    q = dict(XGB_BASE, **p)
    if q['scale_pos_weight'] == 'oran':
        q['scale_pos_weight'] = pos_ratio
    return XGBClassifier(**q, n_jobs=-1, random_state=SEED)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe', action='store_true')
    args = ap.parse_args()
    t_all = time.time()
    d = out_dir(None)
    f = load_train(d)
    X = f[FEATURES].to_numpy(np.float32); y = f.label.to_numpy()
    neg_pos = float((y == 0).sum() / (y == 1).sum())
    print(f'Eğitim (ana küme): {len(f):,} aday satırı, {f.dp_id.nunique():,} KN, {f.route_id.nunique():,} rota; '
          f'negatif/pozitif = {neg_pos:.2f}; bellek {memory_mb()[0]:.0f} MB')

    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups=f.route_id))
    rows = []
    for k, (tr, va) in enumerate(folds):  # B2 aynı katlarda (referans)
        m = evaluate(f.iloc[va], f.tt_min_rem.to_numpy()[va]).mean()
        rows.append(dict(model='B2', ayar='-', kat=k, n_kn_va=f.iloc[va].dp_id.nunique(), **m, sure_sn=0.0))

    jobs = [('RF', p) for p in RF_GRID] + [('XGB', p) for p in XGB_GRID]
    if args.probe:
        jobs = [('RF', RF_GRID[0]), ('XGB', XGB_GRID[0])]
        folds = folds[:1]
    # Kaldığı yerden devam: her (model, ayar, kat) bitince parça dosyasına eklenir; yeniden başlatınca
    # bitenler atlanır. Katlar ve modeller seed'li olduğu için yeniden hesaplanan sonuç aynıdır.
    ckpt = d / 'hp_cv_katlar_parca.csv'
    done = pd.read_csv(ckpt, encoding='utf-8') if ckpt.exists() and not args.probe else pd.DataFrame()
    done_keys = set(zip(done.model, done.ayar, done.kat)) if len(done) else set()
    if done_keys:
        print(f'Devam: {len(done_keys)} fit daha önce bitmiş, atlanıyor.')
    rows += done.to_dict('records')
    for kind, p in jobs:
        key = json.dumps(p, sort_keys=True)
        for k, (tr, va) in enumerate(folds):
            if (kind, key, k) in done_keys:
                continue
            t0 = time.time()
            mdl = make_model(kind, p, neg_pos)
            if kind == 'XGB':
                mdl.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            else:
                mdl.fit(X[tr], y[tr])
            proba = mdl.predict_proba(X[va])[:, 1]
            m = evaluate(f.iloc[va], -proba).mean()
            r = dict(model=kind, ayar=key, kat=k, n_kn_va=f.iloc[va].dp_id.nunique(), **m,
                     sure_sn=time.time() - t0, bellek_tepe_mb=memory_mb()[1])
            if kind == 'XGB':
                r['best_iteration'] = mdl.best_iteration
            rows.append(r)
            if not args.probe:
                pd.DataFrame([r]).to_csv(ckpt, mode='a', header=not ckpt.exists(), index=False,
                                         encoding='utf-8', lineterminator='\n')
            print(f'{kind} {key} kat {k}: Hit@1 {m.hit1:.4f} MRR {m.mrr:.4f} | {r["sure_sn"]:.0f} sn, '
                  f'tepe {r["bellek_tepe_mb"]:.0f} MB' + (f', best_it {r["best_iteration"]}' if kind == 'XGB' else ''),
                  flush=True)
            del mdl

    res = pd.DataFrame(rows)
    if args.probe:
        print(res.to_string()); return
    res.to_csv(d / 'hp_cv_katlar.csv', index=False, encoding='utf-8', float_format='%.5f')
    agg = (res.groupby(['model', 'ayar'], sort=False)
           .agg(hit1=('hit1', 'mean'), hit1_std=('hit1', 'std'), hit3=('hit3', 'mean'), mrr=('mrr', 'mean'),
                sure_sn_kat_ort=('sure_sn', 'mean'), bellek_tepe_mb=('bellek_tepe_mb', 'max'),
                best_iteration_ort=('best_iteration', 'mean'))
           .reset_index())
    agg.to_csv(d / 'hp_cv_ozet.csv', index=False, encoding='utf-8', float_format='%.5f')
    best = {}
    for kind in ['RF', 'XGB']:
        a = agg[agg.model == kind].sort_values(['hit1', 'mrr'], ascending=False).iloc[0]
        p = json.loads(a.ayar)
        if kind == 'XGB':
            p = dict(XGB_BASE, **p); p.pop('early_stopping_rounds')
            p['n_estimators'] = int(round(a.best_iteration_ort)) + 1
            if p['scale_pos_weight'] == 'oran':
                p['scale_pos_weight'] = neg_pos
        best[kind] = dict(params=p, cv_hit1=a.hit1, cv_hit1_std=a.hit1_std, cv_hit3=a.hit3, cv_mrr=a.mrr)
    best['B2_cv'] = res[res.model == 'B2'][['hit1', 'hit3', 'mrr']].mean().to_dict()
    best['meta'] = dict(n_folds=N_FOLDS, seed=SEED, neg_pos=neg_pos, features=FEATURES,
                        toplam_sure_sn=time.time() - t_all, tepe_bellek_mb=memory_mb()[1])
    with open(d / 'hp_en_iyi.json', 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(best, fh, ensure_ascii=False, indent=2)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
    print('\n', agg.to_string())
    print(json.dumps(best, ensure_ascii=False, indent=2))
    print(f'\nToplam {time.time() - t_all:.0f} sn, tepe bellek {memory_mb()[1]:.0f} MB')


if __name__ == '__main__':
    main()
