import gzip
import json
import time


class PacketCodec:
    """Sensör paketlerini dict, list veya gzip formatında kodlar ve çözer."""

    VALID_FORMATS = ("dict", "list", "gzip")

    def encode(
        self,
        device_id,
        feature_columns,
        feature_values,
        true_label,
        fmt="list",
        timestamp=None,
    ):
        if fmt not in self.VALID_FORMATS:
            raise ValueError(f"Desteklenmeyen format: {fmt}. Seçenekler: {self.VALID_FORMATS}")

        if fmt == "dict":
            if len(feature_columns) != len(feature_values):
                raise ValueError("Sütun sayısı ile öznitelik sayısı eşleşmiyor.")
            ozellikler = dict(zip(feature_columns, feature_values))
        else:
            ozellikler = list(feature_values)

        paket = {
            "device_id": str(device_id),
            "timestamp": time.time() if timestamp is None else float(timestamp),
            "true_label": str(true_label),
            "features": ozellikler,
        }

        payload = json.dumps(paket, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json"}

        if fmt == "gzip":
            payload = gzip.compress(payload)
            headers["Content-Encoding"] = "gzip"

        return payload, headers

    def decode(self, raw_body, content_encoding=""):
        ham_boyut = len(raw_body)
        encoding = (content_encoding or "").strip().lower()

        if encoding == "gzip":
            cozulmus = gzip.decompress(raw_body)
        else:
            cozulmus = raw_body

        veri = json.loads(cozulmus.decode("utf-8"))

        if not isinstance(veri, dict) or "features" not in veri:
            raise ValueError("Eksik 'features' verisi.")

        ozellikler = veri["features"]
        if isinstance(ozellikler, list):
            paket_format = "gzip" if encoding == "gzip" else "list"
        elif isinstance(ozellikler, dict):
            paket_format = "gzip-dict" if encoding == "gzip" else "dict"
        else:
            raise ValueError("'features' alanı list veya dict olmalı.")

        return {
            "device_id": str(veri.get("device_id", "bilinmeyen-cihaz")),
            "timestamp": float(veri.get("timestamp", time.time())),
            "true_label": str(veri.get("true_label", "BILINMIYOR")),
            "features": ozellikler,
            "format": paket_format,
            "size_bytes": ham_boyut,
        }
