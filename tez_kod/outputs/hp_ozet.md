# Ayar araması sonucu (22 Aralık 2026)

Yalnız eğitim rotaları kullanıldı: 4.886 rota, 91.939 karar noktası, 999.902 aday satırı. Rota bazlı 5 kat, seed 42. Test seti kullanılmadı. Kod: `08_hiperparametre.py`, değiştirilmeden.

## Seçilenler (ölçüt: ortalama Hit@1)

| Yöntem | Ayar | Hit@1 (± kat std) | Hit@3 | MRR |
|---|---|---|---|---|
| En yakın bölge (B2) | - | 0,7516 ± 0,0042 | 0,9370 | 0,8479 |
| Random Forest | 200 ağaç, max_features 0,5, min_samples_leaf 10, max_samples 0,5 | 0,8600 ± 0,0067 | 0,9598 | 0,9129 |
| XGBoost | max_depth 6, scale_pos_weight 9,88, 1998 ağaç, learning_rate 0,1, subsample 0,8, colsample_bytree 0,8, min_child_weight 10 | 0,8619 ± 0,0066 | 0,9592 | 0,9137 |

## Bütün ayarlar

| Model | Ayar | Hit@1 | Hit@3 | MRR | Ort. en iyi tur |
|---|---|---|---|---|---|
| RF | sqrt, leaf 10 | 0,8540 | 0,9603 | 0,9100 | |
| RF | sqrt, leaf 50 | 0,8457 | 0,9603 | 0,9057 | |
| **RF** | **0,5, leaf 10** | **0,8600** | 0,9598 | 0,9129 | |
| RF | 0,5, leaf 50 | 0,8571 | 0,9604 | 0,9116 | |
| XGB | derinlik 4, ağırlık yok | 0,8608 | 0,9618 | 0,9139 | 633 |
| XGB | derinlik 4, ağırlık 9,88 | 0,8611 | 0,9605 | 0,9136 | 1997 |
| XGB | derinlik 6, ağırlık yok | 0,8611 | 0,9617 | 0,9141 | 268 |
| **XGB** | **derinlik 6, ağırlık 9,88** | **0,8619** | 0,9592 | 0,9137 | 1997 |
| XGB | derinlik 8, ağırlık yok | 0,8612 | 0,9616 | 0,9141 | 149 |
| XGB | derinlik 8, ağırlık 9,88 | 0,8610 | 0,9576 | 0,9127 | 1965 |

## Notlarla karşılaştırma

- CLAUDE.md'deki kısmi sonuçlar aynı çıktı: RF sqrt/leaf 10 0,854, sqrt/leaf 50 0,846, B2 0,752. Eski günlükteki 10 eğitimin Hit@1 ve MRR değerleri dört basamakta aynı.
- Süre farklı: notlarda yaklaşık 50 dakika tahmin edilmişti, bu makinede 96 dakika sürdü.

## Dikkat edilecekler

- Ağırlıklı XGBoost ayarları 2000 ağaç sınırına dayandı (en iyi tur 1861-1999). Seçilen ayarda bu beş katın beşinde de oldu; daha fazla ağaçla sonuç değişebilir.
- Seçilen XGBoost ile ağırlıksız derinlik 6 arasındaki fark 0,0008. Ağırlıksız ayar Hit@3 ve MRR'de biraz daha iyi, ağaç sayısı da yaklaşık 7 kat az.
- XGBoost'ta erken durdurma skorun ölçüldüğü katta yapılıyor, bu yüzden skoru hafif iyimser. RF ile XGBoost farkı bu tablodan yorumlanmamalı.
- Seçilen RF ayarı ızgaranın kenarında (max_features 0,5 en büyük, leaf 10 en küçük değer).

## Ortam

Linux sanal makine: Ubuntu 24.04.5 LTS, Intel Xeon 2,30 GHz, 4 çekirdek, 16 GB bellek, GPU kullanılmadı. Python 3.13.18, scikit-learn 1.10.0, XGBoost 3.4.1, pandas 3.1.2, NumPy 2.5.5 (requirements.txt ile aynı).
