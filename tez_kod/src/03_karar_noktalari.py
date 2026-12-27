"""03: blocks.parquet → decisions.parquet + candidates.parquet (+ eksik zone filtre raporu).

Karar noktası = her Known bloğun sonu (ardından blok varsa). İstasyon → ilk zone karar noktası DEĞİL.
Adaylar   = rotadaki tüm Known zone'lar − mevcut zone. Önceden ziyaret edilenler aday kalır (visited=1).
Etiket    = sonraki blok Known ise o zone 1, diğerleri 0. Sonraki blok Missing → etiketlenemez, aday satırı yok.
Filtreler (ikisi de üretilir, seçim Uğur'da):
  keep_a  rota bazlı: rotada eksik zone'lu Dropoff yok VE etiketlenebilir
  keep_b  lokal: etiketlenebilir VE önceki blok Missing değil (karar noktası eksik zone'a değmiyor)
visited yalnız geçmişten türetilir (mevcut bloktan ÖNCEKİ Known bloklar). Sonraki zone (next_zone) sadece
etiket/değerlendirme içindir, ÖZELLİK DEĞİLDİR.
Çalıştırma: python tez_kod/src/03_karar_noktalari.py [--limit N]
"""
import time

import numpy as np
import pandas as pd

from ortak import parse_args, out_dir


def describe(x):
    x = pd.Series(x)
    return f'min {x.min()}, medyan {x.median():g}, ortalama {x.mean():.2f}, max {x.max()} (n={len(x)})'


def main():
    args = parse_args(__doc__)
    t0 = time.time()
    d = out_dir(args.limit)
    blk = pd.read_parquet(d / 'blocks.parquet').sort_values(['route_idx', 'block_index'])

    dec_rows = []
    C = {k: [] for k in ['dp_id', 'route_idx', 'candidate_zone', 'label', 'visited']}
    dp_id = 0
    for (ridx, rid), g in blk.groupby(['route_idx', 'route_id'], sort=True):
        kind = g['block_kind'].to_numpy(); tok = g['token'].to_numpy(); bidx = g['block_index'].to_numpy()
        station = g['station_code'].iat[0]; has_missing = bool(g['route_has_missing_zone'].iat[0])
        known = kind == 'Known'
        zones = np.array(sorted(set(tok[known])), dtype=object)
        zpos = {z: i for i, z in enumerate(zones)}
        first_seen = np.full(len(zones), np.iinfo(np.int64).max)
        for i in np.flatnonzero(known):
            k = zpos[tok[i]]; first_seen[k] = min(first_seen[k], bidx[i])
        K = len(zones)
        dp_in_route = 0
        for i in range(len(g) - 1):
            if kind[i] != 'Known':
                continue
            nxt_kind, prev_kind = kind[i + 1], kind[i - 1]  # i>=1 her zaman (i=0 istasyon)
            labelable = nxt_kind == 'Known'
            cur = zpos[tok[i]]
            nxt_zone = tok[i + 1] if labelable else None
            keep_a = labelable and not has_missing
            keep_b = labelable and prev_kind != 'Missing'
            visited_mask = first_seen < bidx[i]        # mevcut bloktan önce görülmüş zone'lar
            cand = np.array([k for k in range(K) if k != cur], dtype=np.int64)
            pos_visited = None
            if labelable:
                lab = (cand == zpos[nxt_zone]).astype(np.int8)
                assert lab.sum() == 1, (rid, i, 'pozitif sayısı', lab.sum())
                pos_visited = bool(visited_mask[zpos[nxt_zone]])
                C['dp_id'].append(np.full(len(cand), dp_id, np.int32))
                C['route_idx'].append(np.full(len(cand), ridx, np.int32))
                C['candidate_zone'].append(zones[cand])
                C['label'].append(lab)
                C['visited'].append(visited_mask[cand].astype(np.int8))
            dec_rows.append(dict(
                dp_id=dp_id, route_id=rid, route_idx=ridx, station_code=station, dp_index=dp_in_route,
                block_index=int(bidx[i]), current_zone=tok[i],
                last_stop_id=g['last_stop_id'].iat[i], last_order=int(g['last_order'].iat[i]),
                previous_kind=prev_kind, next_kind=nxt_kind, next_zone=nxt_zone,
                next_block_is_return=bool(g['is_return'].iat[i + 1]),
                labelable=labelable, n_candidates=K - 1, positive_visited=pos_visited,
                route_has_missing_zone=has_missing, keep_a=keep_a, keep_b=keep_b))
            dp_id += 1
            dp_in_route += 1

    dec = pd.DataFrame(dec_rows)
    dec['next_zone'] = dec['next_zone'].astype('string')
    dec['positive_visited'] = dec['positive_visited'].astype('boolean')
    dec['route_n_dp'] = dec.groupby('route_id')['dp_id'].transform('size')
    # positive_visited, 02'deki is_return ile aynı olmalı (bağımsız iki hesap)
    lab = dec[dec.labelable]
    assert (lab['positive_visited'].astype(bool) == lab['next_block_is_return']).all(), 'visited ≠ is_return'

    cand = pd.DataFrame({k: np.concatenate(v) for k, v in C.items()})
    cand['candidate_zone'] = cand['candidate_zone'].astype('string')
    cand = cand.merge(dec[['dp_id', 'route_id', 'station_code', 'current_zone', 'keep_a', 'keep_b']],
                      on='dp_id', how='left', validate='many_to_one')
    cand = cand[['dp_id', 'route_idx', 'route_id', 'station_code', 'current_zone', 'candidate_zone',
                 'label', 'visited', 'keep_a', 'keep_b']]
    # Global kontroller
    pos = cand.groupby('dp_id')['label'].sum()
    assert (pos == 1).all() and len(pos) == int(dec.labelable.sum()), 'karar noktası başına tam 1 pozitif değil'
    assert (cand['candidate_zone'] != cand['current_zone']).all()
    assert not cand.duplicated(['dp_id', 'candidate_zone']).any()
    assert (cand.groupby('dp_id').size().values == dec.loc[dec.labelable, 'n_candidates'].values).all()

    dec.to_parquet(d / 'decisions.parquet', index=False)
    cand.to_parquet(d / 'candidates.parquet', index=False)

    # ---------- Rapor ----------
    print(f'Rota: {dec.route_id.nunique()} | karar noktası (tümü): {len(dec)} | etiketlenebilir: {int(dec.labelable.sum())} '
          f'| sonraki blok Missing (etiketsiz): {int((~dec.labelable).sum())}')
    print(f'Aday satırı: {len(cand)} | pozitif: {int(cand.label.sum())} | negatif: {int((cand.label == 0).sum())} '
          f'| assert: her etiketlenebilir karar noktasında tam 1 pozitif ✓')
    for name, m in [('etiketlenebilir', dec.labelable), ('(a) rota bazlı', dec.keep_a), ('(b) lokal', dec.keep_b)]:
        s = dec[m]
        pv = s['positive_visited'].astype(bool)
        print(f'\n[{name}] rota {s.route_id.nunique()} | karar noktası {len(s)} | aday satırı {int(s.n_candidates.sum())}')
        print(f'   aday sayısı / karar noktası: {describe(s.n_candidates)}')
        print(f'   geri dönüş geçişi (pozitif aday visited=1): {int(pv.sum())} / {len(s)} = {pv.mean():.2%}')

    base = dec.groupby('station_code').agg(rota=('route_id', 'nunique'), kn=('dp_id', 'size'))
    rows = []
    for st, r in base.iterrows():
        a = dec[(dec.station_code == st) & dec.keep_a]; b = dec[(dec.station_code == st) & dec.keep_b]
        rows.append(dict(istasyon=st, rota=r.rota, kn=r.kn,
                         a_rota=a.route_id.nunique(), a_rota_pct=100 * a.route_id.nunique() / r.rota,
                         a_kn=len(a), a_kn_pct=100 * len(a) / r.kn,
                         b_rota=b.route_id.nunique(), b_rota_pct=100 * b.route_id.nunique() / r.rota,
                         b_kn=len(b), b_kn_pct=100 * len(b) / r.kn))
    t = pd.DataFrame(rows)
    tot = dict(istasyon='TOPLAM', rota=t.rota.sum(), kn=t.kn.sum(), a_rota=t.a_rota.sum(), a_kn=t.a_kn.sum(),
               b_rota=t.b_rota.sum(), b_kn=t.b_kn.sum())
    for x in 'ab':
        tot[f'{x}_rota_pct'] = 100 * tot[f'{x}_rota'] / tot['rota']; tot[f'{x}_kn_pct'] = 100 * tot[f'{x}_kn'] / tot['kn']
    t = pd.concat([t, pd.DataFrame([tot])], ignore_index=True)
    t.to_csv(d / 'filtre_istasyon_tablosu.csv', index=False, encoding='utf-8', float_format='%.1f')
    print('\nİstasyon tablosu (orijinal = tüm rotalar / tüm karar noktaları; kn = karar noktası):')
    print(t.to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    print(f'\nYazıldı: {d / "decisions.parquet"} ({len(dec)} satır), {d / "candidates.parquet"} ({len(cand)} satır), '
          f'filtre_istasyon_tablosu.csv — {time.time()-t0:.1f} sn')


if __name__ == '__main__':
    main()
