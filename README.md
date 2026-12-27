# Kurye sırada hangi bölgeye gider?

Pamukkale Üniversitesi Endüstri Mühendisliği lisans bitirme tezimin kodu ve demosu.

**[Canlı demoyu aç](https://claude.ai/artifact/448dkwmWm1XXQtMdFPpkMP)**

![Demo: kuryenin bulunduğu bölge, modelin tahmini ve tahminin nedeni](docs/demo.png)

> **In English:** Given a delivery driver who has just finished a zone, which zone comes next? I trained Random Forest and XGBoost on 4,886 real Amazon routes and tested them once on 1,222 held-out routes. XGBoost picks the right zone first 86.4% of the time. Always going to the nearest zone gets 75.3%, and a simple hand-written rule based on zone codes gets 84.9%. The demo runs the trained models in the browser. The rest of this page is in Turkish.

## Problem

Kurye bir teslimat bölgesini bitirdiğinde, teslimatı kalan bölgelerden birine geçer. Model bu seçimi tahmin eder. Doğru cevap, sürücünün o gün gerçekten gittiği bölgedir.

Veri, [2021 Amazon Last Mile Routing Research Challenge](https://registry.opendata.aws/amazon-last-mile-challenges/) eğitim bölümünden geliyor: 6.112 rota, 17 istasyon, 904.527 durak.

## Sonuçlar

Test setinde 1.222 rota ve 22.899 karar var. Hit@1, ilk tahminin doğru çıkma oranı. Hit@3, doğru bölgenin ilk üç tahminde olma oranı.

| Yöntem | Hit@1 | %95 güven aralığı | Hit@3 |
|---|---|---|---|
| Rastgele seçim | %18,3 | 18,1–18,6 | %42,1 |
| En yakın bölge kuralı | %75,3 | 74,8–75,9 | %93,9 |
| Lojistik regresyon | %84,4 | 83,8–85,1 | %95,5 |
| Bölge kodu kuralı | %84,9 | 84,2–85,7 | %94,3 |
| Random Forest | %86,1 | 85,5–86,8 | %96,1 |
| Sinir ağı (MLP) | %86,1 | 85,5–86,8 | %96,1 |
| XGBoost | %86,4 | 85,8–87,0 | %96,0 |

- XGBoost, en yakın bölge kuralının ilk tahmindeki hatalarını %45 azaltıyor.
- Kazancın büyük kısmı bölge kodlarından geliyor. Eğitim gerektirmeyen bölge kodu kuralı, XGBoost'un yalnız 1,4 puan gerisinde (%95 güven aralığı 1,1–1,8 puan).
- XGBoost ile Random Forest arasındaki fark 0,3 puan. İstatistiksel olarak sıfırdan farklı ama pratikte küçük.

Bütün tablolar `tez_kod/outputs/` içinde. Ana tablo `karsilastirma_test.csv`.

## Yöntem

Her karar anında teslimatı kalan bölgelerin hepsi aday olur. Model her adaya bir olasılık verir, en yüksek olasılıklı bölge tahmin sayılır. Süre, mesafe, bölge kodu benzerliği ve kalan iş gibi 23 özellik var. Tanımları `ozellik_tablosu.csv` dosyasında.

Sonucun şişmemesi için:

- Rotalar %80 eğitim, %20 test olarak ayrıldı. Bir rotanın kararları iki tarafa bölünmedi.
- Ayar araması yalnız eğitim rotalarında, 5 katlı çapraz doğrulamayla yapıldı. Modeller test setinde bir kez çalıştırıldı.
- Sızıntı testi, karar anından sonraki durakların sırasını karıştırıp özelliklerin değişmediğini kontrol eder.

## Sınırlar

- Çalışma sürücünün ne yapacağını tahmin eder. Rotayı kısalttığını ya da maliyeti düşürdüğünü göstermez.
- Süreler Amazon'un tahmini, ölçülmüş yolculuk süresi değil.
- Veri 2018 yazında ABD'de toplandı. Başka ülke ve şirketlerde sınanmadı.

## Demoyu çalıştırma

`demo/index.html` dosyasını tarayıcıda aç. Kurulum ve internet gerekmez. Seattle, Boston ve Los Angeles'tan birer test rotası var.

Tarayıcıdaki hesabın Python'daki tahminlerle aynı olduğunu kontrol etmek için:

```
node demo/test/dogrula.js
```

## Kodu çalıştırma

Python 3.13 ile (Windows):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Ham veri yaklaşık 3,3 GB ve repoda yok. AWS CLI ile proje köküne indir:

```
aws s3 sync --no-sign-request s3://amazon-last-mile-challenges/almrrc2021/ ./amazon_delivery_dataset/
```

Scriptler `tez_kod/src/` içinde, numara sırasıyla çalışır:

| Script | İş |
|---|---|
| `01`–`04` | Durak, bölge, karar anı ve özellik tabloları |
| `05`–`07` | Basit kurallar ve eğitim/test bölmesi |
| `08`, `11`, `12` | Modeller ve ayar araması (`11` tanım dosyası, ayrıca çalıştırılmaz) |
| `09 --testi-ac` | Test setinde karşılaştırma |
| `10` | Özellik önemi |
| `13`, `14` | 70/30, 75/25 ve 80/20 bölme denemesi |

`09`, ayarları `08` ve `12`'nin çıktılarından okur. Bu dosyalar repoda olduğu için ayar aramasını atlayabilirsin. Önce küçük bir deneme için `01`–`05` scriptleri `--limit 6` ile çalışır:

```
python tez_kod/src/01_duraklar.py --limit 6
```

Sızıntı kontrolleri `tez_kod/tests/` içinde. Çalışmaları için önce `01`–`06` ile ara tabloları üretmek gerekir. `demo/hazirla.py` ayrıca `shapely` ister.

## Veri ve lisans

Amazon verisi [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) lisanslı, ticari amaçla kullanılamaz. `demo/veri/` ve `demo/test/beklenen.json` bu veriden türetildi: üç rota seçildi, bölge alanları ve model tahminleri eklendi. Aynı koşul bu dosyalar için de geçerli.

Kaynak: Merchán ve diğerleri, [2021 Amazon Last Mile Routing Research Challenge: Data Set](https://pubsonline.informs.org/doi/10.1287/trsc.2022.1173), *Transportation Science* 58(1), 2024.

Demodaki yazı tipi [Figtree](https://github.com/erikdkennedy/figtree), SIL Open Font License 1.1.
