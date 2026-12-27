"""11: Ek modeller: lojistik regresyon (LR) ve küçük yapay sinir ağı (MLP).

model_yap(kind, params) eğitilmemiş bir sklearn Pipeline döndürür. Girdi, 08'deki FEATURES sırasında ham dizidir.
Ön işleme Pipeline'ın içindedir, ortalama ve standart sapma yalnız fit verisinden öğrenilir:
  1. NaN -> 0. Ana kümede NaN yalnız zid_d_n1 (harf bölgesi farklı) ve zid_d_n2, zid_d_l2 (üst bölge farklı)
     sütunlarında var. Bu durumları zid_same_l1 ve zid_same_l1n1 zaten işaretlediği için bilgi kaybolmaz.
  2. log=True ise sağa çarpık süre, mesafe ve sıra özelliklerine log(1 + x). Sabit dönüşüm, veriden bir şey öğrenmez.
  3. StandardScaler.
params: 'log' + sınıflandırıcının kendi ayarları.
MLP'de early_stopping kapalı: sklearn doğrulamayı satır bazında ayırır, aynı rota iki tarafa düşer.
Epoch sayısı (max_iter) 12_ek_arama.py'de rota bazlı katlarda seçilir, burada sabit çalışır.
"""
import importlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ortak import SEED

FEATURES = importlib.import_module('08_hiperparametre').FEATURES
LOG = ['tt_min', 'tt_mean', 'tt_min_rank', 'tt_min_gap', 'tt_min_rem', 'tt_mean_rem', 'tt_min_rem_rank',
       'tt_min_rem_gap', 'geo_dist_km', 'depot_dist_km']
LOG_J = [FEATURES.index(c) for c in LOG]


def hazirla(X, log):
    X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)   # kopya döndürür, girdi değişmez
    if log:
        X[:, LOG_J] = np.log1p(X[:, LOG_J])
    return X


def model_yap(kind, params):
    p = dict(params)
    log = p.pop('log')
    if kind == 'LR':
        m = LogisticRegression(max_iter=2000, **p)
    elif kind == 'MLP':
        p['hidden_layer_sizes'] = tuple(p['hidden_layer_sizes'])  # JSON'dan liste gelir
        # n_iter_no_change = max_iter: eğitim kaybına bakıp erken durmasın, epoch sayısı sabit kalsın
        m = MLPClassifier(**p, early_stopping=False, n_iter_no_change=p['max_iter'], random_state=SEED)
    else:
        raise ValueError(kind)
    return make_pipeline(FunctionTransformer(hazirla, kw_args=dict(log=log)), StandardScaler(), m)
