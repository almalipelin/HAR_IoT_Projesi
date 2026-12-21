# Cihaz Sınıfına Göre Model Önerisi

Bu dosya `karsilastirma.py` tarafından `results/karsilastirma.csv` sonuçlarından otomatik üretilmiştir. Boyutlar joblib dosya boyutudur; C koduna veya ağırlık dizisine dönüştürülmüş model genelde daha küçüktür (üst sınır kabul edin).

Referans (güçlü) model: **SVM (RBF)** — accuracy %95.05, macro F1 %94.99, 9954.4 KB, 561 öznitelik, tek tahmin 0.819 ms.

## Mikrodenetleyici (KB seviyesi RAM, bütçe ≤ 100 KB)
- Öneri: **DT-d10** — accuracy %86.26, macro F1 %85.90, 37.0 KB, 561 öznitelik, tek tahmin 0.072 ms.
- Gerekçe: Bütçeye sığan en isabetli model; referansa göre 8.79 puan kayıp, 269 kat daha küçük. Ancak MCU'nun 561 özniteliği ham sinyalden hesaplaması gerekir.
- Not: Yalnızca çıkarım verisi (float32) sayılırsa **RF-10** ~56 KB'a iner ve %90.70 ile bütçeye girer (joblib: 787 KB); C dizisine aktarılırsa daha iyi seçenektir.

## Akıllı saat / bileklik (bütçe ≤ 2 MB)
- Öneri: **MLP (64)** — accuracy %95.35, macro F1 %95.35, 1148.6 KB, 561 öznitelik, tek tahmin 0.122 ms.
- Gerekçe: Bu bütçedeki en yüksek accuracy; referansa göre 0.31 puan daha iyi, 9 kat daha küçük, tahmin süresi pil açısından önemsiz.

## Telefon / Raspberry Pi (MB seviyesi bellek, boyut kısıtı pratikte yok)
- Öneri: **MLP (64)** — accuracy %95.35, macro F1 %95.35, 1148.6 KB, 561 öznitelik, tek tahmin 0.122 ms.
- Gerekçe: Tüm modeller sığar; en yüksek accuracy seçilir, tahmin süresi gerçek zamanlı akış için yeterli.

## Bulut
- Öneri: **SVM (RBF)** — accuracy %95.05, macro F1 %94.99, 9954.4 KB, 561 öznitelik, tek tahmin 0.819 ms (ya da yukarıdaki en iyi model).
- Gerekçe: Bellek/enerji kısıtı yok, paketler toplu tahmin edilebilir; bedeli ağ gecikmesi ve sürekli bağlantı ihtiyacıdır.

## Öznitelik azaltma (ayrıntı: ozellik_azaltma.csv)
- **RF-10 top50** — accuracy %86.83, macro F1 %86.74, 611.7 KB, 50 öznitelik, tek tahmin 0.743 ms.
- **DT-d10 top50** — accuracy %84.59, macro F1 %84.32, 36.1 KB, 50 öznitelik, tek tahmin 0.152 ms.
- **RF-10 top20** — accuracy %81.44, macro F1 %81.23, 785.7 KB, 20 öznitelik, tek tahmin 0.569 ms.
- **DT-d10 top20** — accuracy %80.86, macro F1 %80.79, 39.8 KB, 20 öznitelik, tek tahmin 0.182 ms.
- Ağaçlarda dosya boyutunu öznitelik sayısı değil düğüm sayısı belirler; bu yüzden boyut neredeyse değişmez.
- RF-100 önem sıralamasının başını birbiriyle çok ilişkili yerçekimi/açı öznitelikleri tutar; ilk 20'de hareket dinamiği azaldığı için yürüme sınıfları zayıflar. Kazanç boyutta değil, cihazda hesaplanan öznitelik sayısındadır.

## SITTING / STANDING karışıklığı
- Referans modelde SITTING→STANDING 51, STANDING→SITTING 29 hata.
- Küçük modelde (RF-10) SITTING→STANDING 57, STANDING→SITTING 52 hata.
