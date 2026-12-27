"""01: route_data + actual_sequences → stops.parquet (rota-durak tablosu).

Her satır bir (route_id, stop_id). route_score bilerek ALINMAZ (yasak özellik, tabloya hiç girmez).
Çalıştırma: python tez_kod/src/01_duraklar.py [--limit N]
"""
import time

import pandas as pd

from ortak import TRAIN_INPUTS, parse_args, out_dir, stream, zone, first_route_ids

ROUTE_FIELDS = ['station_code', 'date_YYYY_MM_DD', 'departure_time_utc', 'executor_capacity_cm3']


def main():
    args = parse_args(__doc__)
    t0 = time.time()
    keep = first_route_ids(args.limit)
    keep_set = None if keep is None else set(keep)

    cols = {k: [] for k in ['route_id', 'route_idx', 'station_code', 'date', 'departure_time_utc',
                            'executor_capacity_cm3', 'stop_id', 'stop_type', 'is_station', 'lat', 'lng',
                            'zone_id', 'zone_missing']}
    route_stops = {}
    rstats = {}
    for rid, r in stream(TRAIN_INPUTS / 'route_data.json', rstats):
        if keep_set is not None and rid not in keep_set:
            if len(route_stops) == len(keep_set):
                break
            continue
        ridx = len(route_stops)
        route_stops[rid] = set(r['stops'])
        n_station = 0
        for sid, s in r['stops'].items():
            is_station = s['type'] == 'Station'
            n_station += is_station
            z = zone(s)
            cols['route_id'].append(rid); cols['route_idx'].append(ridx)
            cols['station_code'].append(r['station_code']); cols['date'].append(r['date_YYYY_MM_DD'])
            cols['departure_time_utc'].append(r['departure_time_utc'])
            cols['executor_capacity_cm3'].append(r['executor_capacity_cm3'])
            cols['stop_id'].append(sid); cols['stop_type'].append(s['type']); cols['is_station'].append(is_station)
            cols['lat'].append(s['lat']); cols['lng'].append(s['lng'])
            cols['zone_id'].append(z)
            cols['zone_missing'].append(z is None and not is_station)
        assert n_station == 1, (rid, 'istasyon sayısı', n_station)
    print(f'route_data okundu: {len(route_stops)} rota, {len(cols["route_id"])} durak ({time.time()-t0:.1f} sn)', flush=True)

    order = {}
    for rid, a in stream(TRAIN_INPUTS / 'actual_sequences.json'):
        if rid in route_stops:
            seq = a['actual']
            assert set(seq) == route_stops[rid], (rid, 'actual durak kümesi route_data ile farklı')
            assert sorted(seq.values()) == list(range(len(seq))), (rid, 'sıra 0..n-1 permütasyonu değil')
            order[rid] = seq
            if len(order) == len(route_stops):
                break
    assert set(order) == set(route_stops), 'actual_sequences içinde eksik rota'

    df = pd.DataFrame(cols)
    df['actual_order'] = [int(order[r][s]) for r, s in zip(df['route_id'], df['stop_id'])]
    assert (df.loc[df['is_station'], 'actual_order'] == 0).all(), 'istasyon sırası 0 değil'
    df['zone_id'] = df['zone_id'].astype('string')
    g = df.groupby('route_id', sort=False)
    df['route_n_stops'] = g['stop_id'].transform('size')
    df['route_n_missing_zone_dropoff'] = g['zone_missing'].transform('sum')
    df['route_has_missing_zone'] = df['route_n_missing_zone_dropoff'] > 0
    df = df.sort_values(['route_idx', 'actual_order'], kind='stable').reset_index(drop=True)

    out = out_dir(args.limit) / 'stops.parquet'
    df.to_parquet(out, index=False)

    drop = df[~df['is_station']]
    per_route = df.drop_duplicates('route_id')
    zones_per_route = drop.dropna(subset=['zone_id']).groupby('route_id')['zone_id'].nunique()
    print(f'route_data NaN filtresi: ham "NaN" {rstats.get("raw_nan")}, null\'a çevrilen {rstats.get("nan_to_null")}'
          f' (tam okuma: {rstats.get("complete")})')
    print(f'Rota: {df["route_id"].nunique()} | istasyon kodu: {df["station_code"].nunique()} | '
          f'gün: {df["date"].nunique()} ({df["date"].min()} → {df["date"].max()})')
    print(f'Durak: {len(df)} | Station: {int(df["is_station"].sum())} | Dropoff: {len(drop)}')
    print(f'Eksik zone_id (tüm duraklar): {int(df["zone_id"].isna().sum())} | '
          f'sadece Dropoff: {int(drop["zone_id"].isna().sum())} ({drop["zone_id"].isna().mean():.2%})')
    print(f'Eksik zone\'lu Dropoff içeren rota: {int(per_route["route_has_missing_zone"].sum())}')
    print(f'Rota başına ortalama durak: {per_route["route_n_stops"].mean():.1f} | '
          f'ortalama farklı zone: {zones_per_route.mean():.1f}')
    print(f'Yazıldı: {out} ({len(df)} satır, {len(df.columns)} sütun) — {time.time()-t0:.1f} sn')
    return df


if __name__ == '__main__':
    main()
