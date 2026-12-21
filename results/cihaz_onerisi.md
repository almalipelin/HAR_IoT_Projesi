# Cihaz Sınıfına Göre Model Önerisi

Bu dosya `karsilastirma.py` tarafından `results/karsilastirma.csv` sonuçlarından otomatik üretilmiştir. Boyutlar joblib dosya boyutudur (Python nesnesi); C koduna veya ağırlık dizisine dönüştürülmüş bir model genelde daha küçük olur, yani bunlar üst sınır kabul edilmelidir.

Referans (en güçlü) model: **SVM (RBF)** — accuracy %95.05, macro F1 %94.99, 9954.4 KB, 561 öznitelik, tek tahmin 1.044 ms.

## Mikrodenetleyici (KB seviyesi RAM, bütçe ≤ 100 KB)
- Öneri: **DT-d10** — accuracy %86.26, macro F1 %85.90, 37.0 KB, 561 öznitelik, tek tahmin 0.068 ms.
- Gerekçe: Bütçeye sığan modellerin en isabetlisi; referansa göre 8.79 puan kayıp, 269 kat daha küçük; tek tahmin 0.068 ms. Ancak MCU'nun 561 özniteliğin tamamını ham sinyalden hesaplaması gerekir; derinlik 10'luk bir ağaç bunların yalnızca küçük bir kısmını kullanır.
- Not: joblib yerine yalnızca çıkarım verisi (float32) sayılırsa **RF-10** ~56 KB'a iner ve %90.70 accuracy ile bu bütçeye girer (joblib: 787 KB). RAM'i 256 KB+ olan MCU'larda, ağırlıklar C dizisine aktarılırsa daha iyi seçenektir.

## Akıllı saat / bileklik (bütçe ≤ 2 MB)
- Öneri: **MLP (64)** — accuracy %95.35, macro F1 %95.35, 1148.6 KB, 561 öznitelik, tek tahmin 0.187 ms.
- Gerekçe: Bu bütçedeki en yüksek accuracy; referansa göre 0.31 puan daha iyi, 9 kat daha küçük, tahmin süresi pil açısından önemsiz düzeyde.

## Telefon / Raspberry Pi (MB seviyesi bellek, boyut kısıtı pratikte yok)
- Öneri: **MLP (64)** — accuracy %95.35, macro F1 %95.35, 1148.6 KB, 561 öznitelik, tek tahmin 0.187 ms.
- Gerekçe: Tüm modeller sığar; en yüksek accuracy'yi veren model seçilir. Tek örnek tahmin süresi gerçek zamanlı akış için yeterli.

## Bulut
- Öneri: **SVM (RBF)** — accuracy %95.05, macro F1 %94.99, 9954.4 KB, 561 öznitelik, tek tahmin 1.044 ms (ya da yukarıdaki en iyi model).
- Gerekçe: Bellek/enerji kısıtı yok; çok cihazdan gelen paketler toplu (batch) tahmin edilebilir, en doğru model tercih edilir. Bedeli ağ gecikmesi ve cihazın sürekli bağlı olma ihtiyacıdır.

## Öznitelik azaltma hakkında
- Ağaç modellerinde dosya boyutunu öznitelik sayısı değil düğüm sayısı belirler; bu yüzden top-20/top-50 modelleri tam modellerle hemen hemen aynı boyuttadır.
- RF-100 önem sıralamasının başını birbiriyle çok ilişkili yerçekimi/açı (tGravityAcc, angle) öznitelikleri tutar; ilk 20'de hareket dinamiği öznitelikleri az kaldığı için yürüme sınıfları zayıflar. Kazanç boyutta değil, cihazda hesaplanması gereken öznitelik sayısındadır.

## SITTING / STANDING karışıklığı
- Referans modelde SITTING→STANDING 51, STANDING→SITTING 29 hata.
- Küçük modelde (RF-10) SITTING→STANDING 57, STANDING→SITTING 52 hata.
