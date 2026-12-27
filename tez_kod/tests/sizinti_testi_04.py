"""04 sızıntı testi (salt okunur). Verilen çıktı klasöründeki ilk --routes rotanın TÜM karar noktaları için:
 1) GELECEK KARIŞTIRMA: karar anından sonraki durakların gerçek sırası rastgele karıştırılır → özellikler
    features.parquet'teki değerlerle birebir aynı olmalı (gelecek hiçbir özelliğe sızmıyor).
 2) NEGATİF KONTROL: prefix'teki bir durak gelecekteki bir durakla yer değiştirir → en az bir özellik
    DEĞİŞMELİ (test sızıntıyı yakalayabilecek kadar hassas).
 3) STATİK: route_static actual_order sütunu silinmiş girdiyle aynı sonucu verir.
 4) PİLOT EŞİTSİZLİĞİ (bağımsız hesap): tt_min(son durak→aday) ≥ pilot directed_min_seconds(mevcut zone→aday).
Çalıştırma: python tez_kod/tests/sizinti_testi_04.py [--limit N] [--routes R]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from ortak import ROOT, TRAIN_INPUTS, SEED, out_dir, stream  # noqa: E402

spec = importlib.util.spec_from_file_location('f04', SRC / '04_sure_ozellikleri.py')
f04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f04)

ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int); ap.add_argument('--routes', type=int, default=50)
args = ap.parse_args()
d = out_dir(args.limit)
rng = np.random.default_rng(SEED)
stops = pd.read_parquet(d / 'stops.parquet', columns=['route_id', 'stop_id', 'is_station', 'lat', 'lng', 'zone_id', 'actual_order'])
dec = pd.read_parquet(d / 'decisions.parquet'); dec = dec[dec.labelable]
feat = pd.read_parquet(d / 'features.parquet')
F = f04.FEATURE_NAMES


def same(a, b):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-6, atol=1e-4, equal_nan=True)


n_dp = fut_ok = neg_changed = neg_tried = 0
for i, (rid, matrix) in enumerate(stream(TRAIN_INPUTS / 'travel_times.json')):
    if i >= args.routes:
        break
    g = stops[stops.route_id == rid]
    st = f04.route_static(g, matrix)
    st2 = f04.route_static(g.drop(columns=['actual_order']), matrix)                      # (3)
    assert all(np.array_equal(st[k], st2[k]) for k in ['M', 'stop_zone', 'n_stops', 'clat', 'depot']), 'statik bilgi sıraya bağlı!'
    orders = dict(zip(g.stop_id, g.actual_order.astype(int)))
    for dp_id, lo, ls in zip(*[dec[dec.route_id == rid][c] for c in ['dp_id', 'last_order', 'last_stop_id']]):
        n_dp += 1
        ref = feat[feat.dp_id == dp_id].sort_values('candidate_zone')
        # (1) gelecek karıştırma
        fut = [s for s, o in orders.items() if o > lo]
        newo = dict(orders); perm = rng.permutation(len(fut))
        for s, p in zip(fut, perm):
            newo[s] = lo + 1 + p
        r = f04.route_features(st, newo, [(dp_id, lo, ls)])
        got = pd.DataFrame({k: np.concatenate(r[k]) for k in ['candidate_zone'] + F}).sort_values('candidate_zone')
        assert list(got.candidate_zone) == list(ref.candidate_zone)
        bad = [k for k in F if not same(got[k], ref[k])]
        assert not bad, (rid, dp_id, 'gelecek karıştırınca değişen özellik', bad)
        fut_ok += 1
        # (2) negatif kontrol: son durak hariç bir prefix durağı ↔ bir gelecek durağı
        past = [s for s, o in orders.items() if 0 < o < lo]
        if past and fut:
            a, b = past[rng.integers(len(past))], fut[rng.integers(len(fut))]
            sw = dict(orders); sw[a], sw[b] = orders[b], orders[a]
            r2 = f04.route_features(st, sw, [(dp_id, lo, ls)])
            g2 = pd.DataFrame({k: np.concatenate(r2[k]) for k in ['candidate_zone'] + F}).sort_values('candidate_zone')
            neg_tried += 1
            neg_changed += any(not same(g2[k], ref[k]) for k in F)
print(f'(1) gelecek karıştırma: {fut_ok}/{n_dp} karar noktasında {len(F)} özelliğin hepsi birebir aynı ✓')
print(f'(2) negatif kontrol: prefix↔gelecek takasında özellik değişen KN {neg_changed}/{neg_tried}')
print(f'(3) statik bilgi actual_order olmadan aynı ✓ ({min(i, args.routes)} rota)')

# (4) pilot eşitsizliği
P = ROOT / 'thesis_analysis' / 'bolge_gecis_pilot' / 'ornek_ogrenme_tablosu.csv'
if not P.exists():
    print('(4) pilot tablosu repoda yok, atlandı')
    sys.exit()
pl = pd.read_csv(P, encoding='utf-8', keep_default_na=False, dtype={'route_id': str, 'current_zone': str, 'candidate_zone': str})
pl = pl[pl.current_zone != '__STATION__'][['route_id', 'current_zone', 'candidate_zone', 'directed_min_seconds']]
m = feat.merge(pl, on=['route_id', 'current_zone', 'candidate_zone'], how='inner')
if len(m):
    viol = int((m.tt_min + 1e-3 < m.directed_min_seconds).sum())
    eq = int(np.isclose(m.tt_min, m.directed_min_seconds).sum())
    print(f'(4) pilot: {len(m)} aday satırında tt_min ≥ pilot directed_min ihlali {viol} | eşit olan {eq}')
else:
    print('(4) pilot rotaları bu çıktıda yok, atlandı')
