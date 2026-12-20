import time
import pandas as pd
import requests

SUNUCU_URL = "http://127.0.0.1:5000/tahmin"
OZET_URL = "http://127.0.0.1:5000/ozet"

# Canlı demoda kaç paket gönderileceği ve paketler arası bekleme süresi (saniye)
PAKET_SAYISI = 30
ARALIK_SANIYE = 1.0

test_df = pd.read_csv("test.csv")

# test.csv aktiviteler sırayla dizili olduğu için farklı sınıfların gelmesi adına karıştırarak seç
ornekler = test_df.sample(n=PAKET_SAYISI, random_state=42)

ozellik_sutunlari = [
    col for col in test_df.columns if col not in ["subject", "Activity"]
]

print(f"Sanal giyilebilir sensör başlatıldı ({PAKET_SAYISI} paket gönderilecek)...\n")

for sira, (_, satir) in enumerate(ornekler.iterrows(), start=1):
    ozellikler = {col: float(satir[col]) for col in ozellik_sutunlari}
    gercek_etiket = str(satir["Activity"])

    paket = {
        "timestamp": time.time(),
        "true_label": gercek_etiket,
        "features": ozellikler,
    }

    try:
        cevap = requests.post(SUNUCU_URL, json=paket, timeout=5)
        if cevap.status_code == 200:
            sonuc = cevap.json()
            print(
                f"Gönderildi #{sira:03d} | "
                f"Sunucu Tahmini: {sonuc['tahmin']:<18} | "
                f"Boyut: {sonuc['paket_boyutu_kb']:.2f} KB | "
                f"Gecikme: {sonuc['gecikme_ms']:.1f} ms"
            )
        else:
            print(f"Sunucu hatası (#{sira:03d}): {cevap.status_code} - {cevap.text}")
    except requests.exceptions.ConnectionError:
        print("HATA: Sunucuya bağlanılamadı! Önce 'python sunucu.py' komutunu çalıştır.")
        break

    time.sleep(ARALIK_SANIYE)

# Tüm paketler bitince sunucudan genel özeti çek
try:
    ozet_cevap = requests.get(OZET_URL, timeout=5)
    if ozet_cevap.status_code == 200:
        o = ozet_cevap.json()
        print("\n--- Simülasyon Özeti ---")
        print(f"Toplam Paket        : {o.get('toplam_paket')}")
        print(f"Doğru Tahmin        : {o.get('dogru_sayisi')}")
        print(f"Canlı Doğruluk      : %{o.get('dogruluk_yuzde')}")
        print(f"Ortalama Gecikme    : {o.get('ort_gecikme_ms')} ms")
        print(f"Ortalama Paket Boyut: {o.get('ort_paket_boyutu_kb')} KB")
except requests.exceptions.RequestException:
    pass
