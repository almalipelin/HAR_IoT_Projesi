import time
import joblib
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

# Eğitilmiş modeli ve eğitimdeki sütun sırasını yükle
paket = joblib.load("har_model.pkl")
model = paket["model"]
feature_columns = paket["feature_columns"]

# Canlı demo istatistikleri
toplam_paket = 0
dogru_sayisi = 0
gecikmeler_ms = []
paket_boyutlari_byte = []


@app.route("/tahmin", methods=["POST"])
def tahmin():
    global toplam_paket, dogru_sayisi

    # Gelen JSON paketinin ham boyutunu (byte) ölç
    ham_boyut = len(request.get_data())
    veri = request.get_json()

    if not veri or "features" not in veri:
        return jsonify({"hata": "Eksik 'features' verisi"}), 400

    gonderim_zamani = veri.get("timestamp", time.time())
    gercek = veri.get("true_label", "BILINMIYOR")
    ozellikler = veri["features"]

    # Özellikleri eğitimdeki aynı sütun sırasıyla DataFrame'e çevir
    X_yeni = pd.DataFrame([ozellikler], columns=feature_columns)

    # Tahmin ve güven skorunu hesapla
    tahmin_edilen = model.predict(X_yeni)[0]
    olasiliklar = model.predict_proba(X_yeni)[0]
    guven = float(max(olasiliklar)) * 100

    # Yerel iletim + tahmin gecikmesi (milisaniye)
    gecikme_ms = (time.time() - gonderim_zamani) * 1000

    # Sayaçları güncelle
    toplam_paket += 1
    durum = "DOGRU" if tahmin_edilen == gercek else "YANLIS"
    if durum == "DOGRU":
        dogru_sayisi += 1
    gecikmeler_ms.append(gecikme_ms)
    paket_boyutlari_byte.append(ham_boyut)

    anlik_basari = (dogru_sayisi / toplam_paket) * 100

    print(
        f"Paket #{toplam_paket:03d} | "
        f"Tahmin: {tahmin_edilen:<18} (%{guven:5.1f}) | "
        f"Gerçek: {gercek:<18} | {durum:<6} | "
        f"Boyut: {ham_boyut / 1024:.2f} KB | "
        f"Gecikme: {gecikme_ms:.1f} ms | "
        f"Anlık Başarı: %{anlik_basari:.1f}",
        flush=True,
    )

    return jsonify(
        {
            "paket_no": toplam_paket,
            "tahmin": tahmin_edilen,
            "guven_yuzde": round(guven, 2),
            "gecikme_ms": round(gecikme_ms, 2),
            "paket_boyutu_kb": round(ham_boyut / 1024, 2),
        }
    )


@app.route("/ozet", methods=["GET"])
def ozet():
    if toplam_paket == 0:
        return jsonify({"mesaj": "Henüz paket alınmadı."})

    return jsonify(
        {
            "toplam_paket": toplam_paket,
            "dogru_sayisi": dogru_sayisi,
            "dogruluk_yuzde": round((dogru_sayisi / toplam_paket) * 100, 2),
            "ort_gecikme_ms": round(sum(gecikmeler_ms) / len(gecikmeler_ms), 2),
            "ort_paket_boyutu_kb": round(
                (sum(paket_boyutlari_byte) / len(paket_boyutlari_byte)) / 1024, 2
            ),
        }
    )


if __name__ == "__main__":
    print("IoT HAR Sunucusu başlatıldı -> http://127.0.0.1:5000", flush=True)
    print("Sensör verisi bekleniyor...\n", flush=True)
    app.run(host="127.0.0.1", port=5000, debug=False)
