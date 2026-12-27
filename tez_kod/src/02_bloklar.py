"""02: stops.parquet → blocks.parquet (sürücünün gerçek sırasından zone blokları).

Blok mantığı pilot_inceleme.py blocks() ile birebir (ortak.blocks). Bütün rotalar işlenir; eksik zone
filtresi burada UYGULANMAZ, bayraklar taşınır (karar 03'te, (a) rota bazlı / (b) lokal).
Çalıştırma: python tez_kod/src/02_bloklar.py [--limit N]
"""
import time

import pandas as pd

from ortak import parse_args, out_dir, blocks, blocks_selftest


def main():
    args = parse_args(__doc__)
    t0 = time.time()
    print('Pilot blok birim testleri geçti:', blocks_selftest())
    d = out_dir(args.limit)
    stops = pd.read_parquet(d / 'stops.parquet',
                            columns=['route_id', 'route_idx', 'station_code', 'stop_id', 'stop_type',
                                     'zone_id', 'actual_order', 'route_has_missing_zone'])
    rows = []
    for (ridx, rid), g in stops.groupby(['route_idx', 'route_id'], sort=True):
        route = {'stops': {s: {'type': t, 'zone_id': (None if pd.isna(z) else z)}
                           for s, t, z in zip(g['stop_id'], g['stop_type'], g['zone_id'])}}
        actual = {'actual': dict(zip(g['stop_id'], g['actual_order'].astype(int)))}
        bs, _ = blocks(route, actual)
        station, has_missing = g['station_code'].iat[0], bool(g['route_has_missing_zone'].iat[0])
        seen = set()
        for i, b in enumerate(bs):
            prev = bs[i - 1] if i else None
            nxt = bs[i + 1] if i + 1 < len(bs) else None
            # pilot ile aynı geçiş durumu: bu bloğa GİRİŞ eksik zone'a değiyor mu?
            state = 'start' if not prev else 'interrupted_missing' \
                if b['kind'] == 'Missing' or prev['kind'] == 'Missing' else 'observed'
            rows.append(dict(
                route_id=rid, route_idx=ridx, station_code=station, block_index=i,
                block_kind=b['kind'], token=b['token'],
                zone_id=b['token'] if b['kind'] == 'Known' else None,
                first_order=b['first_order'], last_order=b['last_order'], stop_count=len(b['stop_ids']),
                first_stop_id=b['stop_ids'][0], last_stop_id=b['stop_ids'][-1], stop_ids=';'.join(b['stop_ids']),
                previous_token=prev['token'] if prev else None, next_token=nxt['token'] if nxt else None,
                previous_kind=prev['kind'] if prev else None, next_kind=nxt['kind'] if nxt else None,
                transition_status=state,
                is_return=b['kind'] == 'Known' and b['token'] in seen,
                route_has_missing_zone=has_missing, route_n_blocks=len(bs)))
            if b['kind'] == 'Known':
                seen.add(b['token'])
    df = pd.DataFrame(rows)
    for c in ['zone_id', 'previous_token', 'next_token', 'previous_kind', 'next_kind']:
        df[c] = df[c].astype('string')
    # Tutarlılık: her durak tam bir blokta
    assert df['stop_count'].sum() == len(stops), 'blok durak toplamı ≠ durak sayısı'
    out = d / 'blocks.parquet'
    df.to_parquet(out, index=False)

    known = df[df['block_kind'] == 'Known']
    per_route = df.drop_duplicates('route_id')
    zones = known.groupby('route_id')['zone_id'].nunique()
    print(f'Rota: {df["route_id"].nunique()} | Blok: {len(df)} '
          f'(Station {int((df.block_kind == "Station").sum())}, Known {len(known)}, '
          f'Missing {int((df.block_kind == "Missing").sum())})')
    print(f'Geri dönüş (is_return) blok: {int(df["is_return"].sum())} | geri dönüşlü rota: '
          f'{known[known.is_return].route_id.nunique()}')
    print(f'Rota başına: ortalama blok {per_route.route_n_blocks.mean():.1f}, Known blok {known.groupby("route_id").size().mean():.1f}, '
          f'farklı zone {zones.mean():.1f}')
    print(f'transition_status: {df["transition_status"].value_counts().to_dict()}')
    print(f'Eksik zone bayraklı rota: {int(per_route.route_has_missing_zone.sum())} | '
          f'Blok durak toplamı = durak sayısı: {df.stop_count.sum()} = {len(stops)}')
    print(f'Yazıldı: {out} ({len(df)} satır, {len(df.columns)} sütun) — {time.time()-t0:.1f} sn')


if __name__ == '__main__':
    main()
