"""04: travel_times (ijson akışı) + stops + decisions + candidates → features.parquet + özellik tablosu.

SIZINTI KURALI: her karar noktasının özellikleri `dp_features(st, prefix)` ile hesaplanır. Bu fonksiyon
yalnız (i) rotanın hareket öncesi statik bilgisini (duraklar, zone'lar, koordinatlar, travel_times) ve
(ii) prefix'i = karar anına kadar teslim edilmiş durakların gerçek sırası (son eleman = mevcut bloğun son
durağı) görür. Gerçek sıranın geri kalanı, next_zone, label, route_score, scan_status ve kimlikler
fonksiyona hiç verilmez. Test: tez_kod/tests/sizinti_testi_04.py
Çalıştırma: python tez_kod/src/04_sure_ozellikleri.py [--limit N]
"""
import math
import re
import time

import numpy as np
import pandas as pd

from ortak import TRAIN_INPUTS, parse_args, out_dir, stream, memory_mb

ZID = re.compile(r'^([A-Z])-(\d+)\.(\d+)([A-Z])$')

# (ad, düzey, tanım) — tezdeki özellik tablosu buradan üretilir
FEATURES = [
    ('tt_min', 'aday', 'Mevcut bloğun son durağından adayın duraklarına travel_times süresinin minimumu (sn). "En yakın zone" baseline\'ı buna dayanır.'),
    ('tt_mean', 'aday', 'Aynı sürelerin adayın tüm duraklarına ortalaması (sn).'),
    ('tt_min_rank', 'aday', 'tt_min\'e göre karar noktasındaki adaylar arasında sıra (1 = en yakın; eşitlikte en küçük sıra).'),
    ('tt_min_gap', 'aday', 'tt_min − karar noktasındaki en küçük tt_min (sn); en yakına göre fazladan süre.'),
    ('tt_min_rem', 'aday', 'tt_min, yalnız adayın henüz teslim edilmemiş durakları üzerinden (sn); kalan durak yoksa NaN.'),
    ('tt_mean_rem', 'aday', 'tt_mean, yalnız henüz teslim edilmemiş duraklar üzerinden (sn); kalan durak yoksa NaN.'),
    ('tt_min_rem_rank', 'aday', 'tt_min_rem\'e göre sıra, yalnız kalan durağı olan adaylar arasında (1 = en yakın); yoksa NaN.'),
    ('tt_min_rem_gap', 'aday', 'tt_min_rem − karar noktasındaki en küçük tt_min_rem (sn); yoksa NaN.'),
    ('visited', 'aday', '1 = aday zone mevcut bloktan önceki bir blokta ziyaret edilmiş (yalnız geçmiş sıra).'),
    ('cand_n_stops', 'aday', 'Adayın rotadaki toplam durak sayısı (hareket öncesi bilinir).'),
    ('cand_n_remaining', 'aday', 'Adayın karar anında henüz teslim edilmemiş durak sayısı (toplam − geçmişte teslim edilen).'),
    ('geo_dist_km', 'aday', 'Mevcut zone merkezi ile aday zone merkezi arası haversine mesafe (km); merkez = zone duraklarının ortalama enlem/boylamı.'),
    ('depot_dist_km', 'aday', 'Aday zone merkezinin istasyona (depo) haversine mesafesi (km).'),
    ('zid_same_l1', 'aday', 'zone_id H-N.MX biçiminde; 1 = aday ile mevcut zone aynı harf bölgesinde (H).'),
    ('zid_same_l1n1', 'aday', '1 = aynı üst bölge (H-N aynı).'),
    ('zid_same_l1n1n2', 'aday', '1 = aynı alt bölge (H-N.M aynı).'),
    ('zid_d_n1', 'aday', '|N farkı| (üst numara farkı); harf bölgesi farklıysa NaN.'),
    ('zid_d_n2', 'aday', '|M farkı| (alt numara farkı); üst bölge farklıysa NaN.'),
    ('zid_d_l2', 'aday', '|X harf farkı| (alfabetik sıra farkı); üst bölge farklıysa NaN.'),
    ('zid_rank_diff', 'aday', 'Rotadaki zone_id\'ler sözlük sırasına dizildiğinde aday sırası − mevcut zone sırası (işaretli).'),
    ('progress', 'karar', 'Rotada ilerleme oranı: teslim edilen durak / (toplam durak − 1).'),
    ('n_unvisited_zones', 'karar', 'Karar anında hiç ziyaret edilmemiş zone sayısı (mevcut zone hariç).'),
    ('n_candidates', 'karar', 'Karar noktasındaki aday sayısı (rotadaki zone sayısı − 1).'),
]
FEATURE_NAMES = [f[0] for f in FEATURES]


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    q = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(q, 0, 1)))


def parse_zid(z):
    m = ZID.match(z)
    return (m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)) if m else (None, None, None, None)


def route_static(g, matrix):
    """Rotanın hareket öncesi bilinen bilgisi. g: stops.parquet'in bu rotaya ait satırları (actual_order
    KULLANILMAZ), matrix: travel_times[route_id]."""
    sids = list(matrix.keys())
    assert set(sids) == set(g['stop_id']), 'travel_times durak kümesi ≠ route_data'
    rows = []
    for a in sids:
        r = matrix[a]
        rows.append(list(r.values()) if list(r.keys()) == sids else [r[b] for b in sids])
    M = np.asarray(rows, dtype=np.float64)
    assert np.isfinite(M).all() and (M >= 0).all(), 'travel_times geçersiz değer'
    gi = g.set_index('stop_id').loc[sids]
    zone_of = np.array([None if pd.isna(z) else z for z in gi['zone_id']], dtype=object)
    lat, lng = gi['lat'].to_numpy(float), gi['lng'].to_numpy(float)
    station = int(np.flatnonzero(gi['is_station'].to_numpy())[0])
    zones = sorted({z for z in zone_of if z is not None})
    zpos = {z: k for k, z in enumerate(zones)}
    stop_zone = np.array([zpos[z] if z is not None else -1 for z in zone_of])
    perm = np.argsort(stop_zone, kind='stable'); perm = perm[stop_zone[perm] >= 0]  # zone'a göre gruplu duraklar
    sz = stop_zone[perm]
    starts = np.flatnonzero(np.r_[True, sz[1:] != sz[:-1]])
    n_stops = np.diff(np.r_[starts, len(sz)])
    clat = np.add.reduceat(lat[perm], starts) / n_stops
    clng = np.add.reduceat(lng[perm], starts) / n_stops
    parts = [parse_zid(z) for z in zones]
    return dict(sids=sids, idx={s: i for i, s in enumerate(sids)}, M=M, stop_zone=stop_zone, zones=zones,
                zpos=zpos, perm=perm, starts=starts, n_stops=n_stops, clat=clat, clng=clng,
                depot=haversine_km(clat, clng, lat[station], lng[station]),
                l1=np.array([p[0] for p in parts], dtype=object), n1=np.array([np.nan if p[1] is None else p[1] for p in parts]),
                n2=np.array([np.nan if p[2] is None else p[2] for p in parts]),
                l2=np.array([np.nan if p[3] is None else ord(p[3]) for p in parts]), n=len(sids))


def _rank_min(x):
    """1 = en küçük; eşitlikte en küçük sıra; NaN → NaN."""
    return pd.Series(x).rank(method='min').to_numpy()


def dp_features(st, prefix):
    """TEK karar noktasının aday özellikleri. Yalnız statik rota bilgisi + prefix (teslim edilmiş durakların
    sırası; son eleman mevcut bloğun son durağı) kullanılır. Dönüş: (aday zone listesi, özellik dict'i)."""
    prefix = np.asarray(prefix)
    last = prefix[-1]
    cur = st['stop_zone'][last]
    assert cur >= 0, 'mevcut blok Known olmalı'
    K = len(st['zones'])
    served = np.zeros(st['n'], bool); served[prefix] = True
    # visited: mevcut bloktan ÖNCE görülen zone'lar. Prefix'in sonundaki ardışık cur durakları mevcut bloktur.
    pz = st['stop_zone'][prefix]
    j = len(pz)
    while j > 0 and pz[j - 1] == cur:
        j -= 1
    visited = np.zeros(K, bool)
    seen = pz[:j]; visited[seen[seen >= 0]] = True

    row = st['M'][last][st['perm']]
    srv = served[st['perm']]
    starts = st['starts']
    tt_min = np.minimum.reduceat(row, starts)
    tt_mean = np.add.reduceat(row, starts) / st['n_stops']
    rem_cnt = np.add.reduceat((~srv).astype(np.int64), starts)
    tt_min_rem = np.minimum.reduceat(np.where(srv, np.inf, row), starts)
    tt_min_rem = np.where(rem_cnt > 0, tt_min_rem, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        tt_mean_rem = np.where(rem_cnt > 0, np.add.reduceat(np.where(srv, 0.0, row), starts) / rem_cnt, np.nan)

    c = np.array([k for k in range(K) if k != cur])
    geo = haversine_km(st['clat'][cur], st['clng'][cur], st['clat'][c], st['clng'][c])
    same_l1 = (st['l1'][c] == st['l1'][cur]) & (st['l1'][cur] is not None)
    same_l1n1 = same_l1 & (st['n1'][c] == st['n1'][cur])
    same_l1n1n2 = same_l1n1 & (st['n2'][c] == st['n2'][cur])
    tmin, tminr = tt_min[c], tt_min_rem[c]
    f = dict(
        tt_min=tmin, tt_mean=tt_mean[c], tt_min_rank=_rank_min(tmin), tt_min_gap=tmin - tmin.min(),
        tt_min_rem=tminr, tt_mean_rem=tt_mean_rem[c], tt_min_rem_rank=_rank_min(tminr),
        tt_min_rem_gap=tminr - (np.nanmin(tminr) if np.isfinite(tminr).any() else np.nan),
        visited=visited[c].astype(np.int8), cand_n_stops=st['n_stops'][c], cand_n_remaining=rem_cnt[c],
        geo_dist_km=geo, depot_dist_km=st['depot'][c],
        zid_same_l1=same_l1.astype(np.int8), zid_same_l1n1=same_l1n1.astype(np.int8),
        zid_same_l1n1n2=same_l1n1n2.astype(np.int8),
        zid_d_n1=np.where(same_l1, np.abs(st['n1'][c] - st['n1'][cur]), np.nan),
        zid_d_n2=np.where(same_l1n1, np.abs(st['n2'][c] - st['n2'][cur]), np.nan),
        zid_d_l2=np.where(same_l1n1, np.abs(st['l2'][c] - st['l2'][cur]), np.nan),
        zid_rank_diff=(c - cur).astype(np.int16),  # zones sözlük sırasında tutuluyor
        progress=np.full(len(c), (len(prefix) - 1) / (st['n'] - 1)),
        n_unvisited_zones=np.full(len(c), int(K - 1 - visited.sum() + (visited[cur] if cur < K else 0))),
        n_candidates=np.full(len(c), K - 1),
    )
    return [st['zones'][k] for k in c], f


def route_features(st, orders, dps):
    """Rotadaki karar noktaları için özellikler. orders: stop_id→gerçek sıra; dps: [(dp_id, last_order, last_stop_id)].
    Her karar noktasına yalnız prefix (sıra ≤ last_order) verilir."""
    seq = np.empty(st['n'], dtype=np.int64)
    for s, o in orders.items():
        seq[o] = st['idx'][s]
    out = {k: [] for k in ['dp_id', 'candidate_zone'] + FEATURE_NAMES}
    for dp_id, last_order, last_stop in dps:
        prefix = seq[:last_order + 1]
        assert st['sids'][prefix[-1]] == last_stop, 'prefix son durağı ≠ decisions.last_stop_id'
        cz, f = dp_features(st, prefix)
        out['dp_id'].append(np.full(len(cz), dp_id, np.int32)); out['candidate_zone'].append(np.array(cz, dtype=object))
        for k in FEATURE_NAMES:
            out[k].append(f[k])
    # Rota içinde birleştir (bellek: KN başına binlerce küçük dizi yerine rota başına tek dizi)
    res = {}
    for k, v in out.items():
        a = np.concatenate(v) if v else np.array([])
        res[k] = [a.astype(np.float32) if a.dtype == np.float64 else a]
    return res


def main():
    args = parse_args(__doc__)
    t0 = time.time()
    d = out_dir(args.limit)
    stops = pd.read_parquet(d / 'stops.parquet', columns=['route_id', 'stop_id', 'is_station', 'lat', 'lng',
                                                          'zone_id', 'actual_order'])
    dec = pd.read_parquet(d / 'decisions.parquet')
    dec = dec[dec.labelable]
    cand = pd.read_parquet(d / 'candidates.parquet')
    stops_by_route = {rid: g for rid, g in stops.groupby('route_id', sort=False)}
    dps_by_route = {rid: list(zip(g.dp_id, g.last_order, g.last_stop_id)) for rid, g in dec.groupby('route_id', sort=False)}
    need = set(stops_by_route)
    print(f'Girdi: {len(need)} rota, {len(dec)} etiketlenebilir KN, {len(cand)} aday satırı | '
          f'bellek {memory_mb()[0]:.0f} MB', flush=True)

    acc = {k: [] for k in ['dp_id', 'candidate_zone'] + FEATURE_NAMES}
    tstats = {}; done = 0; peak_route_mb = 0
    for rid, matrix in stream(TRAIN_INPUTS / 'travel_times.json', tstats):
        if rid not in need:
            continue
        g = stops_by_route[rid]
        st = route_static(g, matrix)
        orders = dict(zip(g['stop_id'], g['actual_order'].astype(int)))
        if rid in dps_by_route:
            r = route_features(st, orders, dps_by_route[rid])
            for k in acc:
                acc[k].extend(r[k])
        done += 1
        if done % 1000 == 0:
            cur_mb, pk = memory_mb()
            print(f'  {done}/{len(need)} rota | {time.time()-t0:.0f} sn | bellek {cur_mb:.0f} MB (tepe {pk:.0f} MB)', flush=True)
        if done == len(need) and args.limit is not None:
            break  # tam veride dosya sonuna kadar okunur (NaN sayacı ve bütünlük kontrolü için)
    assert done == len(need), f'travel_times içinde eksik rota: {len(need) - done}'

    feat = pd.DataFrame({k: np.concatenate(v) for k, v in acc.items()})
    del acc
    feat['candidate_zone'] = feat['candidate_zone'].astype('string')
    out = cand.merge(feat, on=['dp_id', 'candidate_zone'], how='left', validate='one_to_one',
                     suffixes=('', '_04'), indicator=True)
    assert (out['_merge'] == 'both').all() and len(out) == len(cand) == len(feat), 'aday kümesi 03 ile uyuşmuyor'
    assert (out['visited'] == out['visited_04']).all(), '04 visited ≠ 03 visited'
    out = out.drop(columns=['_merge', 'visited_04'])
    pos = out[out.label == 1]
    assert (pos['cand_n_remaining'] > 0).all(), 'pozitif aday kalan durağı 0 olamaz'
    out.to_parquet(d / 'features.parquet', index=False)

    tbl = pd.DataFrame(FEATURES, columns=['ozellik', 'duzey', 'tanim'])
    tbl.to_csv(d / 'ozellik_tablosu.csv', index=False, encoding='utf-8')
    cur_mb, pk = memory_mb()
    print(f'\ntravel_times akışı: ham "NaN" {tstats.get("raw_nan")}, null\'a çevrilen {tstats.get("nan_to_null")}, '
          f'tam okuma {tstats.get("complete")}')
    print(f'Özellik satırı: {len(out)} | özellik: {len(FEATURE_NAMES)} | 03 ile aday kümesi ve visited birebir ✓ | '
          f'pozitiflerin hepsinde cand_n_remaining > 0 ✓')
    print(f'Kalan durağı 0 olan aday satırı: {int((out.cand_n_remaining == 0).sum())} '
          f'({(out.cand_n_remaining == 0).mean():.1%}); bunların pozitif olanı: 0')
    s = out[FEATURE_NAMES].describe().T[['count', 'mean', 'min', '50%', 'max']]
    s['NaN'] = len(out) - s['count']
    print(s.drop(columns='count').to_string(float_format=lambda v: f'{v:.3g}'))
    print(f'\nYazıldı: {d / "features.parquet"}, ozellik_tablosu.csv — {time.time()-t0:.0f} sn | '
          f'bellek şimdi {cur_mb:.0f} MB, tepe {pk:.0f} MB')


if __name__ == '__main__':
    main()
