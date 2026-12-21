import argparse
import time
import pandas as pd
import requests
import config
from protocol import PacketCodec


class VirtualSensor:
    """test.csv satırlarını sıralı sensör paketi olarak HTTP sunucusuna gönderir."""

    def __init__(
        self,
        csv_yolu=config.TEST_CSV_PATH,
        tahmin_url=config.TAHMIN_URL,
        ozet_url=config.OZET_URL,
        timeout=config.REQUEST_TIMEOUT,
    ):
        self.tahmin_url = tahmin_url
        self.ozet_url = ozet_url
        self.timeout = timeout
        self.codec = PacketCodec()

        self.test_df = pd.read_csv(csv_yolu)
        self.ozellik_sutunlari = [
            col for col in self.test_df.columns if col not in config.DISLANAN_SUTUNLAR
        ]
        self.mevcut_kisiler = sorted(int(x) for x in self.test_df["subject"].unique())

    def kisi_verisi_getir(self, subject=None, paket_sayisi=config.DEFAULT_PAKET_SAYISI):
        if subject is None:
            secilen_kisi = self.mevcut_kisiler[0]
        elif subject in self.mevcut_kisiler:
            secilen_kisi = subject
        else:
            raise ValueError(
                f"{subject} numaralı kişi test.csv içinde yok. "
                f"Mevcut numaralar: {self.mevcut_kisiler}"
            )

        kisi_df = self.test_df[self.test_df["subject"] == secilen_kisi].reset_index(drop=True)
        akis_df = kisi_df.head(paket_sayisi) if paket_sayisi > 0 else kisi_df
        return secilen_kisi, akis_df

    def paket_gonder(self, device_id, satir, fmt):
        ozellik_degerleri = [float(satir[col]) for col in self.ozellik_sutunlari]
        gercek_etiket = str(satir["Activity"])

        payload, headers = self.codec.encode(
            device_id=device_id,
            feature_columns=self.ozellik_sutunlari,
            feature_values=ozellik_degerleri,
            true_label=gercek_etiket,
            fmt=fmt,
        )
        return requests.post(
            self.tahmin_url,
            data=payload,
            headers=headers,
            timeout=self.timeout,
        )

    def akis_gonder(self, df, device_id, fmt="list", aralik=config.DEFAULT_ARALIK, yazdir=True):
        boyutlar = []
        gecikmeler = []
        dogrular = 0
        uyari_olay = 0
        aktif_uyari_onceki = False

        for sira, (_, satir) in enumerate(df.iterrows(), start=1):
            try:
                cevap = self.paket_gonder(device_id, satir, fmt)
            except requests.exceptions.ConnectionError:
                print("HATA: Sunucuya bağlanılamadı! Önce 'python sunucu.py' çalıştır.")
                return None

            if cevap.status_code != 200:
                print(f"Sunucu hatası (#{sira:03d}): {cevap.status_code} - {cevap.text}")
                continue

            sonuc = cevap.json()
            boyutlar.append(sonuc["paket_boyutu_byte"])
            gecikmeler.append(sonuc["gecikme_ms"])
            if sonuc["dogru_mu"]:
                dogrular += 1

            uyari_var = sonuc["uyari"] is not None
            if uyari_var and not aktif_uyari_onceki:
                uyari_olay += 1
            aktif_uyari_onceki = uyari_var

            if yazdir:
                uyari_metni = f" | [!] {sonuc['uyari']}" if uyari_var else ""
                print(
                    f"[{device_id}] #{sira:03d} | Fmt: {fmt:<4} | "
                    f"Tahmin: {sonuc['tahmin']:<18} | "
                    f"{sonuc['paket_boyutu_kb']:5.2f} KB | "
                    f"{sonuc['gecikme_ms']:5.1f} ms{uyari_metni}"
                )

            if aralik > 0:
                time.sleep(aralik)

        if not boyutlar:
            return None

        ort_byte = sum(boyutlar) / len(boyutlar)
        return {
            "format": fmt,
            "paket": len(boyutlar),
            "dogru": dogrular,
            "uyari_olay": uyari_olay,
            "ort_byte": ort_byte,
            "ort_kb": ort_byte / 1024,
            "ort_ms": sum(gecikmeler) / len(gecikmeler),
        }

    def format_kiyasla(self, df, aralik=config.DEFAULT_KIYASLA_ARALIK):
        print("Format karşılaştırması başlatılıyor (dict -> list -> gzip)...\n")
        rapor = []

        for fmt in self.codec.VALID_FORMATS:
            sonuc = self.akis_gonder(
                df=df,
                device_id=f"kiyasla-{fmt}",
                fmt=fmt,
                aralik=aralik,
                yazdir=False,
            )
            if sonuc is None:
                return
            rapor.append(sonuc)

        referans_byte = rapor[0]["ort_byte"]
        print("--- Paket Formatı Karşılaştırma Tablosu ---")
        print(
            f"{'Format':<8} | {'Ort. Byte':>10} | {'Ort. KB':>8} | "
            f"{'Tasarruf':>9} | {'Ort. ms':>8} | {'Doğru':>7}"
        )
        print("-" * 64)
        for r in rapor:
            tasarruf = (1 - (r["ort_byte"] / referans_byte)) * 100 if referans_byte else 0.0
            print(
                f"{r['format']:<8} | {r['ort_byte']:10.1f} | {r['ort_kb']:8.2f} | "
                f"%{tasarruf:7.1f} | {r['ort_ms']:8.2f} | {r['dogru']:>3}/{r['paket']}"
            )

    def sunucu_ozeti_getir(self):
        try:
            cevap = requests.get(self.ozet_url, timeout=self.timeout)
            if cevap.status_code == 200:
                return cevap.json()
        except requests.exceptions.RequestException:
            pass
        return None


def main():
    parser = argparse.ArgumentParser(description="Sanal Giyilebilir IoT Sensörü (v2 - Modüler)")
    parser.add_argument("--device", default="cihaz-1", help="Cihaz kimliği (ör. bileklik-1)")
    parser.add_argument("--subject", type=int, default=None, help="test.csv içindeki kişi numarası")
    parser.add_argument(
        "--format",
        choices=PacketCodec.VALID_FORMATS,
        default="list",
        help="Paket formatı",
    )
    parser.add_argument(
        "--paket",
        type=int,
        default=config.DEFAULT_PAKET_SAYISI,
        help="Gönderilecek paket sayısı (0 = tüm satırlar)",
    )
    parser.add_argument(
        "--aralik",
        type=float,
        default=config.DEFAULT_ARALIK,
        help="Paketler arası bekleme (saniye)",
    )
    parser.add_argument(
        "--kiyasla",
        action="store_true",
        help="dict, list ve gzip formatlarını kıyasla",
    )
    args = parser.parse_args()

    sensor = VirtualSensor()
    try:
        secilen_kisi, akis_df = sensor.kisi_verisi_getir(args.subject, args.paket)
    except ValueError as e:
        print(f"HATA: {e}")
        return

    print(f"Mevcut subject (kişi) numaraları: {sensor.mevcut_kisiler}")
    print(f"Seçilen kişi: subject={secilen_kisi} | Gönderilecek paket: {len(akis_df)}\n")

    if args.kiyasla:
        sensor.format_kiyasla(akis_df)
        return

    print(f"Sensör başlatıldı -> device={args.device}, format={args.format}, aralik={args.aralik}s\n")
    sonuc = sensor.akis_gonder(
        df=akis_df,
        device_id=args.device,
        fmt=args.format,
        aralik=args.aralik,
        yazdir=True,
    )
    if sonuc is None:
        return

    print("\n--- Bu Cihazın Özeti ---")
    print(f"Cihaz               : {args.device} (subject={secilen_kisi})")
    print(f"Format              : {args.format}")
    print(f"Toplam Paket        : {sonuc['paket']}")
    print(f"Doğru Tahmin        : {sonuc['dogru']} (%{sonuc['dogru'] / sonuc['paket'] * 100:.1f})")
    print(f"Hareketsizlik Uyarı : {sonuc['uyari_olay']} kez")
    print(f"Ortalama Boyut      : {sonuc['ort_kb']:.2f} KB ({sonuc['ort_byte']:.1f} byte)")
    print(f"Ortalama Gecikme    : {sonuc['ort_ms']:.2f} ms")

    ozet = sensor.sunucu_ozeti_getir()
    if ozet and "cihazlar" in ozet:
        print("\n--- Sunucu Genel Özeti (Tüm Cihazlar) ---")
        print(
            f"Toplam Paket: {ozet.get('toplam_paket')} | "
            f"Genel Doğruluk: %{ozet.get('genel_dogruluk_yuzde')}"
        )
        for dev_id, d in ozet["cihazlar"].items():
            print(
                f"  - {dev_id:<12}: {d['paket_sayisi']} paket, %{d['dogruluk_yuzde']} doğru, "
                f"{d['uyari_sayisi']} uyarı, ort {d['ort_paket_boyutu_kb']} KB, {d['ort_gecikme_ms']} ms"
            )


if __name__ == "__main__":
    main()
