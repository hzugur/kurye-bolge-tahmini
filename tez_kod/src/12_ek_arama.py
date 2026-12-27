"""12: LR ve MLP için küçük ayar araması. YALNIZ EĞİTİM rotaları, 08 ile aynı küme, aynı 5 kat, aynı ölçütler.

LR : log dönüşümü (var/yok) x L2 cezası alpha (100 / 1; eski C = 1/alpha).
MLP: gizli katman (32 / 64-32) x alpha (1e-4 / 1e-2), log dönüşümü açık, Adam, batch 512, en çok EPOCH epoch.
     Epoch sayısı, 5 katın ortalama kat dışı logloss'unun en küçük olduğu yerdir (XGB'deki erken durdurma ölçütü).
Seçim ölçütü 08'deki gibi ortalama Hit@1. Seçilen ayar model_yap ile 5 katta baştan eğitilir, bildirilen skor budur.
Çıktı: ek_cv_katlar.csv, ek_cv_ozet.csv, ek_mlp_epoch.csv, hp_en_iyi_ek.json
Çalıştırma: python tez_kod/src/12_ek_arama.py [--probe]
"""
import argparse
import importlib
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from ortak import out_dir, SEED

b08 = importlib.import_module('08_hiperparametre')
e11 = importlib.import_module('11_ek_modeller')
FEATURES = b08.FEATURES
EPOCH = 30
LR_GRID = [dict(log=l, alpha=a) for l, a in itertools.product([False, True], [100.0, 1.0])]
MLP_GRID = [dict(log=True, hidden_layer_sizes=h, alpha=a, batch_size=512, learning_rate_init=1e-3)
            for h, a in itertools.product([[32], [64, 32]], [1e-4, 1e-2])]


def olc(va, proba):
    return b08.evaluate(va, -proba).mean().to_dict()


def fit_olc(kind, p, k, Xtr, ytr, Xva, va):
    """Modeli baştan eğitir, kat dışı ölçütleri döndürür."""
    t0 = time.time()
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter('error' if kind == 'LR' else 'ignore', ConvergenceWarning)
        m = e11.model_yap(kind, p).fit(Xtr, ytr)
        pr = m.predict_proba(Xva)[:, 1]
    return dict(model=kind, ayar=json.dumps(p), kat=k, **olc(va, pr), logloss=log_loss(va.label, pr), sure_sn=time.time() - t0)


def mlp_egrisi(p, k, Xtr, ytr, Xva, va, epoch):
    """Epoch epoch eğitir, her epoch sonunda kat dışı ölçütleri kaydeder."""
    rows = []
    with threadpool_limits(1):
        pipe = e11.model_yap('MLP', dict(p, max_iter=epoch))
        on, m = pipe[:-1], pipe[-1]
        A, B = on.fit_transform(Xtr), on.transform(Xva)
        for e in range(1, epoch + 1):
            m.partial_fit(A, ytr, classes=[0, 1])
            pr = m.predict_proba(B)[:, 1]
            rows.append(dict(ayar=json.dumps(p), kat=k, epoch=e, logloss=log_loss(va.label, pr), **olc(va, pr)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    d = out_dir(None)
    f = b08.load_train(d)
    X, y = f[FEATURES].to_numpy(np.float32), f.label.to_numpy()
    rota = pd.factorize(f.route_id, sort=True)[0]   # sıralı tamsayı kod: 08 ile aynı katlar, metin gruptan çok daha hızlı
    folds = list(GroupKFold(n_splits=b08.N_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups=rota))
    for tr, va in folds:
        assert not np.intersect1d(rota[tr], rota[va]).size
    veri = [(k, X[tr], y[tr], X[va], f.iloc[va][['dp_id', 'label']]) for k, (tr, va) in enumerate(folds)]
    lr, mlp, epoch = LR_GRID, MLP_GRID, EPOCH
    if a.probe:
        veri, lr, mlp, epoch = veri[:1], lr[:1], mlp[-1:], 2
    par = Parallel(n_jobs=4, verbose=5)

    r_lr = pd.DataFrame(par(delayed(fit_olc)('LR', p, *v) for p in lr for v in veri))
    print(r_lr.groupby('ayar', sort=False)[['hit1', 'hit3', 'mrr', 'logloss', 'sure_sn']].mean().to_string(), flush=True)

    eg = pd.DataFrame(sum(par(delayed(mlp_egrisi)(p, *v, epoch) for p in mlp for v in veri), []))
    ort = eg.groupby(['ayar', 'epoch'], sort=False)[['logloss', 'hit1', 'hit3', 'mrr']].mean().reset_index()
    sec = ort.loc[ort.groupby('ayar', sort=False).logloss.idxmin()]
    print(sec.to_string(), flush=True)
    r_mlp = eg.merge(sec[['ayar', 'epoch']], on=['ayar', 'epoch'])
    r_mlp['model'] = 'MLP'
    if a.probe:
        print(f'{time.time() - t0:.0f} sn'); return

    en_lr = json.loads(r_lr.groupby('ayar')[['hit1', 'mrr']].mean().sort_values(['hit1', 'mrr']).index[-1])
    s = sec.sort_values(['hit1', 'mrr']).iloc[-1]
    en_mlp = dict(json.loads(s.ayar), max_iter=int(s.epoch))
    son = pd.DataFrame(par(delayed(fit_olc)('MLP', en_mlp, *v) for v in veri))   # sabit epoch ile baştan
    son['model'] = 'MLP (seçilen, baştan)'
    b2 = pd.DataFrame([dict(model='B2', ayar='-', kat=k, **b08.evaluate(f.iloc[va], f.tt_min_rem.to_numpy()[va]).mean())
                       for k, (tr, va) in enumerate(folds)])
    kat = pd.concat([b2, r_lr, r_mlp, son], ignore_index=True)
    oz = kat.groupby(['model', 'ayar'], sort=False).agg(hit1=('hit1', 'mean'), hit1_std=('hit1', 'std'), hit3=('hit3', 'mean'),
         mrr=('mrr', 'mean'), logloss=('logloss', 'mean'), epoch=('epoch', 'first'), sure_sn=('sure_sn', 'mean')).reset_index()
    for ad, t in [('ek_cv_katlar', kat), ('ek_cv_ozet', oz), ('ek_mlp_epoch', eg)]:
        t.to_csv(d / f'{ad}.csv', index=False, encoding='utf-8', float_format='%.5f', lineterminator='\n')
    def blok(p, t):
        return dict(params=p, cv_hit1=t.hit1.mean(), cv_hit1_std=t.hit1.std(), cv_hit3=t.hit3.mean(), cv_mrr=t.mrr.mean())
    best = dict(LR=blok(en_lr, r_lr[r_lr.ayar == json.dumps(en_lr)]), MLP=blok(en_mlp, son),
                B2_cv=b2[['hit1', 'hit3', 'mrr']].mean().to_dict(),
                meta=dict(n_folds=b08.N_FOLDS, seed=SEED, features=FEATURES, toplam_sure_sn=time.time() - t0))
    (d / 'hp_en_iyi_ek.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8', newline='\n')
    print(oz.to_string()); print(f'Toplam {time.time() - t0:.0f} sn')


if __name__ == '__main__':
    main()
