# HAR IoT Projesi

Akıllı telefon sensör verisinden (UCI HAR, 561 öznitelik) insan aktivitesi tanıma.
Sanal bir giyilebilir sensör, paketleri HTTP ile Flask sunucusuna gönderir; sunucu
eğitilmiş Random Forest modeliyle aktiviteyi tahmin eder.

## Gereksinimler

```powershell
pip install scikit-learn numpy pandas matplotlib joblib flask requests
```

`train.csv` ve `test.csv` proje klasöründe olmalıdır (repoya dahil değildir).
`subject` ve `Activity` sütunları öznitelik olarak kullanılmaz.

## 1. Modeli eğitme (isteğe bağlı)

`har_model.pkl` hazır gelir. Yeniden eğitmek için:

```powershell
python model_egit.py
```

Çıktılar: `har_model.pkl`, `sonuclar.txt`, `confusion_matrix.png`.

## 2. Sunucu

```powershell
python sunucu.py
```

`http://127.0.0.1:5000` üzerinde çalışır. Uç noktalar: `POST /tahmin`, `GET /ozet`, `POST /sifirla`.

## 3. Sanal sensör (ayrı bir terminalde)

```powershell
python sensor.py --device bileklik-1 --subject 2 --format gzip --paket 60
```

Seçenekler: `--device` (cihaz kimliği), `--subject` (test.csv'deki kişi), `--format`
(`dict` | `list` | `gzip`), `--paket` (0 = tüm satırlar), `--aralik` (saniye).
Paket formatlarını karşılaştırmak için:

```powershell
python sensor.py --kiyasla
```

## 4. Kaynak kısıtlı cihazlar için model karşılaştırması

```powershell
python karsilastirma.py
```

SVM, Random Forest (100/10 ağaç), Decision Tree (derinlik 10/5), MLP ve öznitelik
azaltılmış (ilk 20/50) modelleri accuracy, macro F1, eğitim süresi, model boyutu ve
tek örnek tahmin süresine göre karşılaştırır. Sunucu gerekmez; `har_model.pkl`'e dokunmaz.
Çıktılar `results/` klasörüne yazılır:

- `karsilastirma.csv`: tüm metrikler
- `karsilastirma_grafik.png`: accuracy - model boyutu (log) grafiği
- `confusion_referans.png`, `confusion_kucuk.png`: karmaşıklık matrisleri
- `cihaz_onerisi.md`: mikrodenetleyici, saat, telefon/RPi ve bulut için model önerisi

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `config.py` | Adres, port, model yolu, uyarı eşiği |
| `predictor.py` | Modeli yükleyip tahmin üretir |
| `protocol.py` | Paket kodlama/çözme (dict, list, gzip) |
| `tracker.py` | Cihaz bazlı istatistik ve hareketsizlik uyarısı |
| `sunucu.py` | Flask sunucusu |
| `sensor.py` | Sanal sensör istemcisi |
| `model_egit.py` | Model eğitimi |
| `karsilastirma.py` | Model karşılaştırması |
