import time
from flask import Flask, jsonify, request
import config
from predictor import ActivityPredictor
from protocol import PacketCodec
from tracker import DeviceTracker

app = Flask(__name__)

codec = PacketCodec()
predictor = ActivityPredictor(config.MODEL_PATH)
tracker = DeviceTracker(config.HAREKETSIZ_SINIFLAR, config.HAREKETSIZ_ESIGI)


@app.route("/tahmin", methods=["POST"])
def tahmin():
    try:
        paket = codec.decode(
            request.get_data(),
            request.headers.get("Content-Encoding", ""),
        )
        tahmin_edilen, guven = predictor.tahmin_et(paket["features"])
    except (ValueError, OSError) as e:
        return jsonify({"hata": str(e)}), 400

    gecikme_ms = (time.time() - paket["timestamp"]) * 1000
    kayit = tracker.kaydet(
        device_id=paket["device_id"],
        paket_format=paket["format"],
        tahmin=tahmin_edilen,
        gercek=paket["true_label"],
        ham_boyut=paket["size_bytes"],
        gecikme_ms=gecikme_ms,
    )

    durum = "DOGRU" if kayit["dogru_mu"] else "YANLIS"
    uyari_ek = f" | [!] {kayit['uyari']}" if kayit["uyari"] else ""
    print(
        f"[{paket['device_id']:<12}] #{kayit['paket_no']:03d} | Fmt: {paket['format']:<4} | "
        f"Tahmin: {tahmin_edilen:<18} (%{guven:5.1f}) | Gerçek: {paket['true_label']:<18} | "
        f"{durum:<6} | {paket['size_bytes'] / 1024:5.2f} KB | {gecikme_ms:5.1f} ms | "
        f"Başarı: %{kayit['cihaz_basari']:5.1f}{uyari_ek}",
        flush=True,
    )

    return jsonify(
        {
            "device_id": paket["device_id"],
            "paket_no": kayit["paket_no"],
            "format": paket["format"],
            "tahmin": tahmin_edilen,
            "guven_yuzde": round(guven, 2),
            "dogru_mu": kayit["dogru_mu"],
            "gecikme_ms": round(gecikme_ms, 2),
            "paket_boyutu_byte": paket["size_bytes"],
            "paket_boyutu_kb": round(paket["size_bytes"] / 1024, 2),
            "uyari": kayit["uyari"],
        }
    )


@app.route("/ozet", methods=["GET"])
def ozet():
    return jsonify(tracker.ozet())


@app.route("/sifirla", methods=["POST"])
def sifirla():
    tracker.sifirla()
    print("\n--- Sunucu istatistikleri sıfırlandı ---\n", flush=True)
    return jsonify({"durum": "sifirlandi"})


if __name__ == "__main__":
    print(f"IoT HAR Sunucusu (v2 - Modüler) -> {config.BASE_URL}", flush=True)
    print(
        f"Hareketsizlik uyarı kuralı: Art arda {config.HAREKETSIZ_ESIGI} adet "
        f"{sorted(config.HAREKETSIZ_SINIFLAR)}\n",
        flush=True,
    )
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
