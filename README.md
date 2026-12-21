# HAR IoT Projesi

Akıllı telefon ivmeölçer/jiroskop verisinden **insan aktivitesi tanıma** (Human Activity
Recognition). Proje iki parçadan oluşur:

1. **IoT demosu:** Sanal bir giyilebilir sensör (`sensor.py`), test verisini paket paket
   HTTP ile Flask sunucusuna (`sunucu.py`) gönderir. Sunucu eğitilmiş Random Forest
   modeliyle aktiviteyi tahmin eder, cihaz bazlı istatistik tutar ve art arda
   hareketsizlikte (SITTING/LAYING) uyarı üretir. Paketler `dict`, `list` veya `gzip`
   formatında gönderilebilir.
2. **Model karşılaştırması:** `karsilastirma.py`, kaynak kısıtlı cihazlar
   (mikrodenetleyici, akıllı saat, telefon/Raspberry Pi, bulut) için farklı modelleri
   accuracy, model boyutu ve tahmin süresi açısından kıyaslar.

Sınıflar: `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.

## Veri

UCI HAR veri seti (30 kişi, 561 öznitelik). Projede kullanılan CSV sürümü
(`subject` ve `Activity` sütunlu `train.csv` / `test.csv`):

- Kaggle (CSV): https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones
- Orijinal kaynak (UCI): https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

`train.csv` ve `test.csv` dosyalarını proje klasörüne koyun (boyutları nedeniyle repoya
dahil değildir). `subject` (kişi no) ve `Activity` (etiket) öznitelik olarak kullanılmaz.
Train ve test farklı kişilerden oluşur.

## Dosya yapısı

```
HAR_IoT_Projesi/
├── config.py              # Adres, port, model yolu, uyarı eşiği, sensör varsayılanları
├── model_egit.py          # Random Forest eğitimi -> har_model.pkl, sonuclar.txt, confusion_matrix.png
├── predictor.py           # ActivityPredictor: modeli yükler, tahmin + güven üretir
├── protocol.py            # PacketCodec: paket kodlama/çözme (dict, list, gzip)
├── tracker.py             # DeviceTracker: cihaz/format istatistikleri, hareketsizlik uyarısı
├── sunucu.py              # Flask sunucusu (/tahmin, /ozet, /sifirla)
├── sensor.py              # VirtualSensor: test.csv'yi sensör akışı olarak gönderir
├── karsilastirma.py       # Kaynak kısıtlı cihazlar için model karşılaştırması
├── har_model.pkl          # Sunucunun kullandığı eğitilmiş model
├── sonuclar.txt           # model_egit.py metrikleri
├── confusion_matrix.png   # model_egit.py karmaşıklık matrisi
├── results/               # karsilastirma.py çıktıları
│   ├── karsilastirma.csv        # Ana tablo: SVM, MLP, RF-100, RF-10, DT-d10, DT-d5
│   ├── ozellik_azaltma.csv      # İlk 50 / ilk 20 öznitelikle eğitilen modeller
│   ├── karsilastirma_grafik.png # Accuracy - model boyutu (log) grafiği
│   ├── confusion_referans.png   # Referans model (SVM) karmaşıklık matrisi
│   ├── confusion_kucuk.png      # Seçilen küçük model karmaşıklık matrisi
│   └── cihaz_onerisi.md         # Cihaz sınıfına göre model önerisi
├── train.csv, test.csv    # Veri (repoda yok, yukarıdaki linkten)
└── README.md
```

## Kurulum

```powershell
pip install scikit-learn numpy pandas matplotlib joblib flask requests
```

## Çalıştırma

### 1. Modeli eğitme (isteğe bağlı)

`har_model.pkl` hazır gelir. Yeniden eğitmek için:

```powershell
python model_egit.py
```

### 2. Sunucuyu başlatma

```powershell
python sunucu.py
```

`http://127.0.0.1:5000` adresinde çalışır.

| Uç nokta | Açıklama |
|---|---|
| `POST /tahmin` | Sensör paketini alır, aktivite tahmini döner |
| `GET /ozet` | Tüm cihazların ve formatların istatistikleri |
| `POST /sifirla` | İstatistikleri sıfırlar |

### 3. Sanal sensörü çalıştırma (ayrı bir terminalde, sunucu açıkken)

```powershell
python sensor.py --device bileklik-1 --subject 2 --format gzip --paket 60
```

| Seçenek | Açıklama | Varsayılan |
|---|---|---|
| `--device` | Cihaz kimliği | `cihaz-1` |
| `--subject` | test.csv'deki kişi numarası | ilk kişi |
| `--format` | `dict`, `list` veya `gzip` | `list` |
| `--paket` | Gönderilecek paket sayısı (0 = tümü) | 60 |
| `--aralik` | Paketler arası bekleme (s) | 0.4 |
| `--kiyasla` | Üç formatı boyut/gecikme açısından kıyaslar | - |

Birden fazla cihazı denemek için farklı `--device` değerleriyle birkaç terminal açın.

### 4. Model karşılaştırması

```powershell
python karsilastirma.py
```

Sunucu gerekmez ve `har_model.pkl` değişmez. Birkaç dakika sürer (en uzun MLP eğitimi).
Terminalde iki tablo basar ve sonuçları `results/` klasörüne yazar:

- **Ana karşılaştırma** (561 öznitelik): SVM (RBF), MLP (64), RF-100, RF-10, DT-d10, DT-d5
- **Öznitelik azaltma:** RF-100 önem sıralamasına göre ilk 50 / ilk 20 öznitelikle RF-10 ve DT-d10

Her model için test accuracy, macro F1, eğitim süresi, joblib model boyutu (KB), gömülü
boyut tahmini, 200 tekrarlı tek örnek tahmin süresi (ms) ve öznitelik sayısı ölçülür.
Model boyutu ölçülürken modeller sistemin geçici klasörüne kaydedilip silinir; `*.pkl`
dosyaları `.gitignore` ile repo dışında tutulur (`har_model.pkl` hariç).
Tüm modeller `random_state=42` ile eğitilir; accuracy ve boyutlar her çalıştırmada aynı,
süreler ise makineye göre değişir.
