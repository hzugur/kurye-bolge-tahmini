"""06: Kilitli eğitim/test bölmesi → split.parquet (+ bolme_istasyon_tablosu.csv, bolme_ozet.csv).

Birim     : rota (route_id). Bir rotanın tüm karar noktaları/adayları aynı tarafta kalır.
Oran      : %80 eğitim / %20 test, seed = config.SEED (42).
Tabaka    : istasyon (station_code). Rota düzeyinde tabakalı bölme → her istasyonun ~%20'si testte.
            (Grup bütünlüğü korunur: tabakalama rotalar üzerinde yapılır, satırlar üzerinde değil.)
Kapsam    : stops.parquet'teki TÜM rotalar (6.112). (a) ve (b) filtreleri aynı bölmeyi paylaşır.
KİLİT     : split.parquet zaten varsa ÜZERİNE YAZILMAZ; bölme yeniden hesaplanır ve kayıtlıyla birebir
            aynı olduğu assert edilir. Tablolar her çalıştırmada kayıtlı bölmeden yeniden üretilir.
Çalıştırma: python tez_kod/src/06_bolme.py [--limit N]
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ortak import parse_args, out_dir, SEED

TEST_SIZE = 0.20


def make_split(routes):
    """routes: route_id, station_code (route_id'ye göre sıralı). Döner: aynı tablo + split sütunu."""
    r = routes.sort_values('route_id').reset_index(drop=True)
    tr, te = train_test_split(r['route_id'], test_size=TEST_SIZE, random_state=SEED,
                              stratify=r['station_code'])
    r['split'] = np.where(r['route_id'].isin(set(te)), 'test', 'train')
    return r


def main():
    args = parse_args(__doc__)
    t0 = time.time()
    d = out_dir(args.limit)
    routes = (pd.read_parquet(d / 'stops.parquet', columns=['route_id', 'station_code', 'route_n_stops',
                                                            'route_has_missing_zone'])
              .drop_duplicates('route_id'))
    assert routes.route_id.is_unique
    new = make_split(routes[['route_id', 'station_code']])

    path = d / 'split.parquet'
    if path.exists():
        old = pd.read_parquet(path)
        same = old.sort_values('route_id').reset_index(drop=True).equals(new)
        assert same, 'split.parquet kayıtlı bölmeyle UYUŞMUYOR — kilitli bölme değiştirilmez, nedeni incele.'
        print(f'Kilitli bölme mevcut, yeniden hesaplananla birebir aynı ✓ ({path})')
        split = old
    else:
        new.to_parquet(path, index=False)
        split = new
        print(f'Yeni bölme yazıldı: {path}')

    # ---------- İstasyon tablosu (rota + (b) ana karar noktası) ----------
    dec = pd.read_parquet(d / 'decisions.parquet', columns=['dp_id', 'route_id', 'labelable', 'keep_a',
                                                            'keep_b', 'positive_visited'])
    dec = dec[dec.labelable].merge(split[['route_id', 'station_code', 'split']], on='route_id')
    f = pd.read_parquet(d / 'features.parquet', columns=['dp_id', 'keep_b', 'cand_n_remaining'])
    n_rem = f[f.keep_b & (f.cand_n_remaining > 0)].groupby('dp_id').size().rename('n_rem')
    dec = dec.join(n_rem, on='dp_id')

    rt = split.groupby(['station_code', 'split']).size().unstack(fill_value=0)
    kn = dec[dec.keep_b].groupby(['station_code', 'split']).size().unstack(fill_value=0)
    tab = pd.DataFrame({
        'rota_egitim': rt['train'], 'rota_test': rt['test'],
        'test_orani_rota': rt['test'] / rt.sum(axis=1),
        'pay_egitim_rota': rt['train'] / rt['train'].sum(), 'pay_test_rota': rt['test'] / rt['test'].sum(),
        'kn_b_egitim': kn['train'], 'kn_b_test': kn['test'],
        'pay_egitim_kn_b': kn['train'] / kn['train'].sum(), 'pay_test_kn_b': kn['test'] / kn['test'].sum(),
    })
    tab.loc['TOPLAM'] = [rt['train'].sum(), rt['test'].sum(), rt['test'].sum() / rt.values.sum(), 1, 1,
                         kn['train'].sum(), kn['test'].sum(), 1, 1]
    for c in ['rota_egitim', 'rota_test', 'kn_b_egitim', 'kn_b_test']:
        tab[c] = tab[c].astype(int)
    tab.index.name = 'istasyon'
    tab.to_csv(d / 'bolme_istasyon_tablosu.csv', encoding='utf-8', float_format='%.4f')

    # ---------- Özet karşılaştırma (eğitim vs test) ----------
    rinfo = routes.merge(split[['route_id', 'split']], on='route_id')
    rows = []
    for s in ['train', 'test']:
        r = rinfo[rinfo.split == s]; db = dec[(dec.split == s) & dec.keep_b]; da = dec[(dec.split == s) & dec.keep_a]
        rows.append({'kume': 'egitim' if s == 'train' else 'test', 'rota': len(r),
                     'rota_eksik_zone_orani': r.route_has_missing_zone.mean(),
                     'rota_durak_ort': r.route_n_stops.mean(),
                     'kn_b': len(db), 'rota_b': db.route_id.nunique(), 'kn_a': len(da), 'rota_a': da.route_id.nunique(),
                     'geri_donus_orani_b': db.positive_visited.mean(), 'kalan_aday_ort_b': db.n_rem.mean(),
                     'kalan_aday_medyan_b': db.n_rem.median(), 'tek_secenek_kn_b': int((db.n_rem == 1).sum()),
                     'aday_satiri_ana_b': int(db.n_rem.sum())})
    ozet = pd.DataFrame(rows)
    ozet.to_csv(d / 'bolme_ozet.csv', index=False, encoding='utf-8', float_format='%.4f')

    # ---------- Ekran ----------
    pd.set_option('display.width', 200)
    show = tab.copy()
    for c in [c for c in show if c.startswith(('pay_', 'test_orani'))]:
        show[c] = (100 * show[c]).map('{:.1f}%'.format)
    print('\nİstasyon dağılımı (rota ve (b) ana karar noktası):')
    print(show.to_string())
    st = tab.drop('TOPLAM')
    print(f'\nİstasyon payı en büyük mutlak fark — rota: {100 * (st.pay_egitim_rota - st.pay_test_rota).abs().max():.2f} puan, '
          f'KN (b): {100 * (st.pay_egitim_kn_b - st.pay_test_kn_b).abs().max():.2f} puan')
    print('\nÖzet (eğitim vs test):')
    print(ozet.T.to_string(header=False))
    print(f'\n{time.time() - t0:.1f} sn')


if __name__ == '__main__':
    main()
