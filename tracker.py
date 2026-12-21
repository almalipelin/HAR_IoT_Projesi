import threading
import config


class DeviceTracker:
    """Çoklu cihaz sayaçlarını, format istatistiklerini ve uyarı kurallarını tutar."""

    def __init__(self, hareketsiz_siniflar=None, hareketsiz_esigi=None):
        siniflar = (
            config.HAREKETSIZ_SINIFLAR
            if hareketsiz_siniflar is None
            else hareketsiz_siniflar
        )
        esik = (
            config.HAREKETSIZ_ESIGI
            if hareketsiz_esigi is None
            else hareketsiz_esigi
        )

        self.hareketsiz_siniflar = set(siniflar)
        self.hareketsiz_esigi = int(esik)
        self._kilit = threading.Lock()
        self._cihazlar = {}
        self._format_istatistik = {}
        self._toplam_paket = 0
        self._toplam_dogru = 0

    def _cihaz_getir(self, device_id):
        if device_id not in self._cihazlar:
            self._cihazlar[device_id] = {
                "paket_sayisi": 0,
                "dogru_sayisi": 0,
                "hareketsiz_sayac": 0,
                "uyari_sayisi": 0,
                "son_aktivite": None,
                "gecikmeler_ms": [],
                "boyutlar_byte": [],
            }
        return self._cihazlar[device_id]

    def kaydet(self, device_id, paket_format, tahmin, gercek, ham_boyut, gecikme_ms):
        dogru_mu = tahmin == gercek

        with self._kilit:
            self._toplam_paket += 1
            if dogru_mu:
                self._toplam_dogru += 1

            cihaz = self._cihaz_getir(device_id)
            cihaz["paket_sayisi"] += 1
            if dogru_mu:
                cihaz["dogru_sayisi"] += 1
            cihaz["son_aktivite"] = tahmin
            cihaz["gecikmeler_ms"].append(gecikme_ms)
            cihaz["boyutlar_byte"].append(ham_boyut)

            uyari_mesaji = None
            if tahmin in self.hareketsiz_siniflar:
                cihaz["hareketsiz_sayac"] += 1
                if cihaz["hareketsiz_sayac"] == self.hareketsiz_esigi:
                    cihaz["uyari_sayisi"] += 1
                if cihaz["hareketsiz_sayac"] >= self.hareketsiz_esigi:
                    uyari_mesaji = f"HAREKETSIZLIK UYARISI ({cihaz['hareketsiz_sayac']} paket)"
            else:
                cihaz["hareketsiz_sayac"] = 0

            if paket_format not in self._format_istatistik:
                self._format_istatistik[paket_format] = {
                    "paket": 0,
                    "boyut_byte": [],
                    "gecikme_ms": [],
                }
            f_stat = self._format_istatistik[paket_format]
            f_stat["paket"] += 1
            f_stat["boyut_byte"].append(ham_boyut)
            f_stat["gecikme_ms"].append(gecikme_ms)

            return {
                "paket_no": cihaz["paket_sayisi"],
                "dogru_mu": dogru_mu,
                "cihaz_basari": (cihaz["dogru_sayisi"] / cihaz["paket_sayisi"]) * 100,
                "uyari": uyari_mesaji,
            }

    def ozet(self):
        with self._kilit:
            if self._toplam_paket == 0:
                return {"mesaj": "Henüz paket alınmadı."}

            cihaz_ozeti = {}
            for dev_id, c in self._cihazlar.items():
                cihaz_ozeti[dev_id] = {
                    "paket_sayisi": c["paket_sayisi"],
                    "dogru_sayisi": c["dogru_sayisi"],
                    "dogruluk_yuzde": round((c["dogru_sayisi"] / c["paket_sayisi"]) * 100, 2),
                    "uyari_sayisi": c["uyari_sayisi"],
                    "son_aktivite": c["son_aktivite"],
                    "ort_gecikme_ms": round(sum(c["gecikmeler_ms"]) / len(c["gecikmeler_ms"]), 2),
                    "ort_paket_boyutu_kb": round(
                        (sum(c["boyutlar_byte"]) / len(c["boyutlar_byte"])) / 1024, 2
                    ),
                }

            format_ozeti = {}
            for fmt, s in self._format_istatistik.items():
                ort_byte = sum(s["boyut_byte"]) / len(s["boyut_byte"])
                format_ozeti[fmt] = {
                    "paket_sayisi": s["paket"],
                    "ort_boyut_byte": round(ort_byte, 1),
                    "ort_boyut_kb": round(ort_byte / 1024, 2),
                    "ort_gecikme_ms": round(sum(s["gecikme_ms"]) / len(s["gecikme_ms"]), 2),
                }

            return {
                "toplam_paket": self._toplam_paket,
                "toplam_dogru": self._toplam_dogru,
                "genel_dogruluk_yuzde": round((self._toplam_dogru / self._toplam_paket) * 100, 2),
                "cihazlar": cihaz_ozeti,
                "formatlar": format_ozeti,
            }

    def sifirla(self):
        with self._kilit:
            self._cihazlar.clear()
            self._format_istatistik.clear()
            self._toplam_paket = 0
            self._toplam_dogru = 0
