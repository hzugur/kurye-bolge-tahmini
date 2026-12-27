# Bölme oranı denemesi: 70/30, 75/25, 80/20 (22 Aralık 2026)

Yalnız kilitli bölmenin 4.889 eğitim rotası kullanıldı. Kilitli test rotalarında model çalıştırılmadı, ana bölme değişmedi.
Bölme rota bazlı ve istasyona göre tabakalı, her oran 5 seed ile tekrarlandı. Ayarlar sabit, yeniden arama yapılmadı.

## Görülmemiş rotalarda sonuç (5 seed ortalaması)

| Yöntem | Hit@1 70/30 | 75/25 | 80/20 | Hit@3 70/30 | 75/25 | 80/20 | MRR 70/30 | 75/25 | 80/20 |
|---|---|---|---|---|---|---|---|---|---|
| En yakın bölge (B2) | 0,753 | 0,753 | 0,753 | 0,937 | 0,936 | 0,936 | 0,848 | 0,848 | 0,848 |
| Bölge kodu kuralı (B3) | 0,845 | 0,845 | 0,845 | 0,941 | 0,940 | 0,941 | 0,898 | 0,898 | 0,898 |
| Lojistik regresyon | 0,843 | 0,843 | 0,844 | 0,954 | 0,954 | 0,954 | 0,902 | 0,902 | 0,902 |
| Sinir ağı (MLP) | 0,860 | 0,859 | 0,861 | 0,962 | 0,961 | 0,961 | 0,913 | 0,913 | 0,914 |
| Random Forest | 0,861 | 0,861 | 0,861 | 0,959 | 0,960 | 0,959 | 0,913 | 0,913 | 0,913 |
| XGBoost | 0,861 | 0,861 | 0,861 | 0,958 | 0,959 | 0,959 | 0,913 | 0,913 | 0,913 |

Seedler arası standart sapma (Hit@1) 0,001-0,004.

Aynı sınama rotalarında ölçülünce (80/20'nin sınama rotaları üç oranda da eğitim dışı) oranlar arası ortalama Hit@1 farkı
en çok 0,0017 (MLP, 80 - 75). Diğer modellerde 0,0005'in altında.

## Aşırı öğrenme kontrolü (Hit@1, eğitim / sınama)

| Yöntem | 70/30 | 75/25 | 80/20 |
|---|---|---|---|
| Lojistik regresyon | 0,843 / 0,843 | 0,843 / 0,843 | 0,843 / 0,844 |
| Sinir ağı | 0,861 / 0,860 | 0,861 / 0,859 | 0,862 / 0,861 |
| Random Forest | 0,882 / 0,861 | 0,882 / 0,861 | 0,882 / 0,861 |
| XGBoost | 0,916 / 0,861 | 0,914 / 0,861 | 0,911 / 0,861 |

## Sınırlar

- Ortalama sıralama üç oranda aynı (XGB, RF, MLP, B3, LR, B2). İlk üçünün farkı 0,003'ün altında ve sırası seed'e göre değişiyor.
- Model ayarları bu 4.889 rotanın tamamıyla seçildi; mutlak skorlar hafif iyimser olabilir.
- Sınama kısımları seedler arasında örtüşür, seedler bağımsız örnek değildir.

Kod: 13_oran_denemesi.py, 14_oran_tablo.py. Ayrıntı: oran_seed.csv, oran_ozet.csv, oran_eslesik.csv.
