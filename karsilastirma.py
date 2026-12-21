"""
Kaynak kısıtlı cihazlar için HAR model karşılaştırması.

Her model için test accuracy, macro F1, eğitim süresi, joblib model boyutu,
tek örnek tahmin süresi ve öznitelik sayısı ölçülür. Çıktılar results/ klasörüne
yazılır. Mevcut proje dosyalarına (har_model.pkl dahil) dokunulmaz.

Çalıştırma:  python karsilastirma.py
"""

import os
import tempfile
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RS = 42
SONUC_DIR = "results"
ETIKET = "Activity"
DISLANAN = {"subject", ETIKET}  # öznitelik olarak KULLANILMAYACAK sütunlar
TAHMIN_TEKRAR = 200
REFERANS = "SVM (RBF)"
# "Küçük makul model": referansa göre en fazla bu kadar puan accuracy kaybeden en küçük model
MAKUL_KAYIP_PUAN = 5.0

# Cihaz sınıfları için kabaca model boyutu bütçeleri (joblib dosyası, KB)
BUTCE_MCU_KB = 100  # Cortex-M sınıfı: ~256 KB RAM, ~1 MB flash
BUTCE_SAAT_KB = 2048  # akıllı saat / bileklik: birkaç MB depolama, sınırlı pil


def veri_yukle():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    ozellikler = [c for c in train.columns if c not in DISLANAN]
    assert list(train.columns) == list(test.columns), "train/test sütunları farklı"
    assert "subject" not in ozellikler and ETIKET not in ozellikler
    ortak = set(train["subject"]) & set(test["subject"])
    assert not ortak, f"Train/test aynı kişileri içeriyor (sızıntı): {ortak}"
    return (
        train[ozellikler].to_numpy(dtype=np.float64),
        train[ETIKET].astype(str).to_numpy(),
        test[ozellikler].to_numpy(dtype=np.float64),
        test[ETIKET].astype(str).to_numpy(),
        ozellikler,
    )


def model_boyutu_kb(model):
    fd, yol = tempfile.mkstemp(suffix=".joblib")
    os.close(fd)
    try:
        joblib.dump(model, yol)
        return os.path.getsize(yol) / 1024
    finally:
        os.remove(yol)


def gomulu_kb(model):
    """Modelin gömülü cihaza aktarılacak çekirdek verisinin tahmini boyutu (KB).

    joblib dosyası eğitim artıklarını da içerir (ör. MLP'de Adam optimizer durumu ve
    _best_coefs ağırlıkların ~3 katı yer kaplar). Bu tahmin yalnızca çıkarım için
    gereken sayıları sayar:
      - MLP: ağırlık + bias sayısı x 4 byte (float32)
      - SVM: destek vektörleri + dual katsayılar + intercept x 4 byte
      - Ağaç: düğüm sayısı x 11 byte (eşik float32 4 + öznitelik int16 2 +
        sol/sağ çocuk int16 2+2 + yaprak sınıfı 1)
    """
    if isinstance(model, MLPClassifier):
        n = sum(c.size for c in model.coefs_) + sum(b.size for b in model.intercepts_)
        return n * 4 / 1024
    if isinstance(model, SVC):
        n = model.support_vectors_.size + model.dual_coef_.size + model.intercept_.size
        return n * 4 / 1024
    agaclar = model.estimators_ if hasattr(model, "estimators_") else [model]
    return sum(a.tree_.node_count for a in agaclar) * 11 / 1024


def tek_ornek_ms(model, X, tekrar=TAHMIN_TEKRAR):
    ornek = X[:1]
    model.predict(ornek)  # ısınma
    toplam = 0.0
    for i in range(tekrar):
        ornek = X[i % len(X)].reshape(1, -1)
        t0 = time.perf_counter()
        model.predict(ornek)
        toplam += time.perf_counter() - t0
    return toplam / tekrar * 1000


def degerlendir(ad, model, X_tr, y_tr, X_te, y_te):
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    egitim_s = time.perf_counter() - t0
    y_pred = model.predict(X_te)
    satir = {
        "model": ad,
        "oznitelik": X_tr.shape[1],
        "accuracy": accuracy_score(y_te, y_pred) * 100,
        "macro_f1": f1_score(y_te, y_pred, average="macro") * 100,
        "train_accuracy": accuracy_score(y_tr, model.predict(X_tr)) * 100,
        "egitim_s": egitim_s,
        "boyut_kb": model_boyutu_kb(model),
        "gomulu_kb_tahmini": gomulu_kb(model),
        "tahmin_ms": tek_ornek_ms(model, X_te),
    }
    print(
        f"  {ad:<24} acc=%{satir['accuracy']:6.2f}  F1=%{satir['macro_f1']:6.2f}  "
        f"{satir['boyut_kb']:9.1f} KB  {satir['egitim_s']:6.2f} s",
        flush=True,
    )
    return satir, model, y_pred


def confusion_ciz(y_te, y_pred, etiketler, baslik, yol):
    cm = confusion_matrix(y_te, y_pred, labels=etiketler)
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(cm, display_labels=etiketler).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False
    )
    ax.set_title(baslik)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)
    return cm


def grafik_ciz(df, yol):
    fig, ax = plt.subplots(figsize=(11, 7))
    renkler = {"SVM": "#d62728", "Random": "#2ca02c", "Decision": "#1f77b4", "MLP": "#9467bd"}
    for _, r in df.iterrows():
        renk = next((v for k, v in renkler.items() if r["model"].startswith(k)), "gray")
        ax.scatter(r["boyut_kb"], r["accuracy"], s=70, color=renk, edgecolor="black", zorder=3)
        ax.annotate(
            r["model"], (r["boyut_kb"], r["accuracy"]),
            textcoords="offset points", xytext=(7, 4), fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Model boyutu (KB, joblib, log ölçek)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("HAR: Accuracy - Model Boyutu Dengesi")
    ax.grid(True, which="both", alpha=0.3)
    ax.axvline(BUTCE_MCU_KB, color="gray", ls="--", lw=1)
    ax.axvline(BUTCE_SAAT_KB, color="gray", ls=":", lw=1)
    ax.text(BUTCE_MCU_KB, ax.get_ylim()[0], f" MCU bütçesi ({BUTCE_MCU_KB} KB)", fontsize=8, va="bottom")
    ax.text(BUTCE_SAAT_KB, ax.get_ylim()[0], f" saat bütçesi ({BUTCE_SAAT_KB // 1024} MB)", fontsize=8, va="bottom")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def secim_yap(df, butce_kb=None, sutun="boyut_kb"):
    """Bütçeye sığan modeller arasında en yüksek accuracy'li olanı döner."""
    aday = df if butce_kb is None else df[df[sutun] <= butce_kb]
    if aday.empty:
        return None
    return aday.sort_values(["accuracy", "boyut_kb"], ascending=[False, True]).iloc[0]


def satir_metni(r):
    return (
        f"**{r['model']}** — accuracy %{r['accuracy']:.2f}, macro F1 %{r['macro_f1']:.2f}, "
        f"{r['boyut_kb']:.1f} KB, {r['oznitelik']} öznitelik, tek tahmin {r['tahmin_ms']:.3f} ms"
    )


def cihaz_onerisi_yaz(df, ref, kucuk, ss_ref, ss_kucuk, yol):
    mcu = secim_yap(df, BUTCE_MCU_KB)
    saat = secim_yap(df, BUTCE_SAAT_KB)
    tel = secim_yap(df)
    satirlar = [
        "# Cihaz Sınıfına Göre Model Önerisi",
        "",
        "Bu dosya `karsilastirma.py` tarafından `results/karsilastirma.csv` sonuçlarından "
        "otomatik üretilmiştir. Boyutlar joblib dosya boyutudur (Python nesnesi); C koduna "
        "veya ağırlık dizisine dönüştürülmüş bir model genelde daha küçük olur, yani bunlar "
        "üst sınır kabul edilmelidir.",
        "",
        f"Referans (en güçlü) model: {satir_metni(ref)}.",
        "",
        f"## Mikrodenetleyici (KB seviyesi RAM, bütçe ≤ {BUTCE_MCU_KB} KB)",
    ]
    if mcu is not None:
        satirlar += [
            f"- Öneri: {satir_metni(mcu)}.",
            f"- Gerekçe: Bütçeye sığan modellerin en isabetlisi; referansa göre "
            f"{ref['accuracy'] - mcu['accuracy']:.2f} puan kayıp, {ref['boyut_kb'] / mcu['boyut_kb']:.0f} kat "
            f"daha küçük; tek tahmin {mcu['tahmin_ms']:.3f} ms. "
            + (
                f"Ayrıca 561 yerine yalnızca {mcu['oznitelik']} öznitelik hesaplanması gerekir."
                if mcu["oznitelik"] < 561
                else "Ancak MCU'nun 561 özniteliğin tamamını ham sinyalden hesaplaması gerekir; "
                "derinlik 10'luk bir ağaç bunların yalnızca küçük bir kısmını kullanır."
            ),
        ]
    else:
        satirlar.append("- Bütçeye sığan model yok.")
    mcu_alt = secim_yap(df, BUTCE_MCU_KB, sutun="gomulu_kb_tahmini")
    if mcu_alt is not None and (mcu is None or mcu_alt["model"] != mcu["model"]):
        satirlar.append(
            f"- Not: joblib yerine yalnızca çıkarım verisi (float32) sayılırsa "
            f"**{mcu_alt['model']}** ~{mcu_alt['gomulu_kb_tahmini']:.0f} KB'a iner ve "
            f"%{mcu_alt['accuracy']:.2f} accuracy ile bu bütçeye girer (joblib: "
            f"{mcu_alt['boyut_kb']:.0f} KB). RAM'i 256 KB+ olan MCU'larda, ağırlıklar C dizisine "
            f"aktarılırsa daha iyi seçenektir."
        )
    satirlar += ["", f"## Akıllı saat / bileklik (bütçe ≤ {BUTCE_SAAT_KB // 1024} MB)"]
    if saat is not None:
        satirlar += [
            f"- Öneri: {satir_metni(saat)}.",
            f"- Gerekçe: Bu bütçedeki en yüksek accuracy; referansa göre "
            + (
                f"{saat['accuracy'] - ref['accuracy']:.2f} puan daha iyi"
                if saat["accuracy"] >= ref["accuracy"]
                else f"{ref['accuracy'] - saat['accuracy']:.2f} puan kayıp"
            )
            + f", {ref['boyut_kb'] / saat['boyut_kb']:.0f} kat daha küçük, tahmin süresi "
            f"pil açısından önemsiz düzeyde.",
        ]
    satirlar += [
        "",
        "## Telefon / Raspberry Pi (MB seviyesi bellek, boyut kısıtı pratikte yok)",
        f"- Öneri: {satir_metni(tel)}.",
        "- Gerekçe: Tüm modeller sığar; en yüksek accuracy'yi veren model seçilir. "
        "Tek örnek tahmin süresi gerçek zamanlı akış için yeterli.",
        "",
        "## Bulut",
        f"- Öneri: {satir_metni(ref)} (ya da yukarıdaki en iyi model).",
        "- Gerekçe: Bellek/enerji kısıtı yok; çok cihazdan gelen paketler toplu (batch) "
        "tahmin edilebilir, en doğru model tercih edilir. Bedeli ağ gecikmesi ve "
        "cihazın sürekli bağlı olma ihtiyacıdır.",
        "",
        "## Öznitelik azaltma hakkında",
        "- Ağaç modellerinde dosya boyutunu öznitelik sayısı değil düğüm sayısı belirler; "
        "bu yüzden top-20/top-50 modelleri tam modellerle hemen hemen aynı boyuttadır.",
        "- RF-100 önem sıralamasının başını birbiriyle çok ilişkili yerçekimi/açı "
        "(tGravityAcc, angle) öznitelikleri tutar; ilk 20'de hareket dinamiği öznitelikleri az "
        "kaldığı için yürüme sınıfları zayıflar. Kazanç boyutta değil, cihazda hesaplanması "
        "gereken öznitelik sayısındadır.",
        "",
        "## SITTING / STANDING karışıklığı",
        f"- Referans modelde SITTING→STANDING {ss_ref[0]}, STANDING→SITTING {ss_ref[1]} hata.",
        f"- Küçük modelde ({kucuk['model']}) SITTING→STANDING {ss_kucuk[0]}, "
        f"STANDING→SITTING {ss_kucuk[1]} hata.",
        "",
    ]
    with open(yol, "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))
    return mcu, saat, tel


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    os.makedirs(SONUC_DIR, exist_ok=True)

    X_tr, y_tr, X_te, y_te, ozellikler = veri_yukle()
    print(f"Eğitim: {X_tr.shape}, Test: {X_te.shape} (subject ve {ETIKET} öznitelik değil)")
    print(f"Değer aralığı: [{X_tr.min():.2f}, {X_tr.max():.2f}] (veri seti zaten normalize)\n")

    modeller = [
        ("SVM (RBF)", SVC(kernel="rbf", random_state=RS)),
        ("RF-100", RandomForestClassifier(n_estimators=100, random_state=RS)),
        ("RF-10", RandomForestClassifier(n_estimators=10, random_state=RS)),
        ("DT-d10", DecisionTreeClassifier(max_depth=10, random_state=RS)),
        ("DT-d5", DecisionTreeClassifier(max_depth=5, random_state=RS)),
        ("MLP (64)", MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=RS)),
    ]

    sonuclar, egitilmis, tahminler = [], {}, {}
    print("Tüm öznitelikler (561) ile eğitim:")
    for ad, m in modeller:
        satir, model, y_pred = degerlendir(ad, m, X_tr, y_tr, X_te, y_te)
        sonuclar.append(satir)
        egitilmis[ad], tahminler[ad] = model, y_pred

    # Öznitelik azaltma: RF-100'ün (sadece train ile öğrenilmiş) önem sıralaması
    onem = egitilmis["RF-100"].feature_importances_
    sira = np.argsort(onem)[::-1]
    for k in (20, 50):
        idx = sira[:k]
        print(f"\nİlk {k} öznitelik ile eğitim (ilk 5: {[ozellikler[i] for i in idx[:5]]}):")
        for ad, sablon in [
            (f"RF-10 top{k}", RandomForestClassifier(n_estimators=10, random_state=RS)),
            (f"DT-d10 top{k}", DecisionTreeClassifier(max_depth=10, random_state=RS)),
        ]:
            satir, model, y_pred = degerlendir(ad, clone(sablon), X_tr[:, idx], y_tr, X_te[:, idx], y_te)
            sonuclar.append(satir)
            egitilmis[ad], tahminler[ad] = model, y_pred

    df = pd.DataFrame(sonuclar)
    df.round(4).to_csv(os.path.join(SONUC_DIR, "karsilastirma.csv"), index=False, encoding="utf-8")

    # Okunaklı özet tablo
    print("\n" + "=" * 110)
    print(
        f"{'Model':<16} {'Özn.':>5} {'Acc %':>7} {'F1 %':>7} {'Train %':>8} "
        f"{'Eğitim s':>9} {'Boyut KB':>11} {'Gömülü KB*':>11} {'Tahmin ms':>10} {'Δacc':>7}"
    )
    print("-" * 110)
    ref = df[df["model"] == REFERANS].iloc[0]
    for _, r in df.iterrows():
        print(
            f"{r['model']:<16} {r['oznitelik']:>5} {r['accuracy']:7.2f} {r['macro_f1']:7.2f} "
            f"{r['train_accuracy']:8.2f} {r['egitim_s']:9.2f} {r['boyut_kb']:11.1f} "
            f"{r['gomulu_kb_tahmini']:11.1f} {r['tahmin_ms']:10.3f} "
            f"{r['accuracy'] - ref['accuracy']:+7.2f}"
        )
    print("=" * 110)
    print("Boyut KB = joblib dosyası (istenen ölçüt). *Gömülü KB = yalnızca çıkarım için")
    print("gereken sayıların tahmini (float32); formül için gomulu_kb() fonksiyonuna bakın.")

    # Doğrulama / şüpheli sonuç kontrolleri
    print("\nKontroller:")
    for _, r in df.iterrows():
        if r["accuracy"] >= 99.5:
            print(f"  [!] {r['model']}: test accuracy %{r['accuracy']:.2f} — veri sızıntısı olabilir, incele.")
    tam_ezber = df[df["train_accuracy"] >= 99.9]["model"].tolist()
    print(f"  Train'de ~%100 olan modeller (test %'si makul, ezber/aşırı uyum işareti): {tam_ezber}")
    if not (df["accuracy"] >= 99.5).any():
        print("  Hiçbir modelde şüpheli yüksek (%99.5+) test accuracy yok.")
    print(f"  Train/test kişileri ayrık (subject-bazlı bölme): evet")
    rf100 = df[df["model"] == "RF-100"].iloc[0]
    print(f"  RF-100 accuracy %{rf100['accuracy']:.2f} (sonuclar.txt'teki önceki eğitim: %92.60)")

    # Küçük makul model: referansa göre <= MAKUL_KAYIP_PUAN kayıplı en küçük model
    makul = df[df["accuracy"] >= ref["accuracy"] - MAKUL_KAYIP_PUAN]
    kucuk = makul.sort_values("boyut_kb").iloc[0]
    print(
        f"\nKüçük makul model (≤{MAKUL_KAYIP_PUAN:.0f} puan kayıp içinde en küçük): "
        f"{kucuk['model']} — %{kucuk['accuracy']:.2f}, {kucuk['boyut_kb']:.1f} KB "
        f"(referans {ref['boyut_kb']:.1f} KB, {ref['boyut_kb'] / kucuk['boyut_kb']:.0f}x küçük)"
    )

    etiketler = sorted(np.unique(y_tr))
    i_sit, i_sta = etiketler.index("SITTING"), etiketler.index("STANDING")
    cm_ref = confusion_ciz(
        y_te, tahminler[REFERANS], etiketler,
        f"Referans: {REFERANS} (acc %{ref['accuracy']:.2f}, {ref['boyut_kb']:.0f} KB)",
        os.path.join(SONUC_DIR, "confusion_referans.png"),
    )
    cm_kucuk = confusion_ciz(
        y_te, tahminler[kucuk["model"]], etiketler,
        f"Küçük: {kucuk['model']} (acc %{kucuk['accuracy']:.2f}, {kucuk['boyut_kb']:.0f} KB)",
        os.path.join(SONUC_DIR, "confusion_kucuk.png"),
    )
    ss_ref = (int(cm_ref[i_sit, i_sta]), int(cm_ref[i_sta, i_sit]))
    ss_kucuk = (int(cm_kucuk[i_sit, i_sta]), int(cm_kucuk[i_sta, i_sit]))
    print(f"SITTING↔STANDING hataları  referans: {ss_ref}  küçük: {ss_kucuk}  (SIT→STA, STA→SIT)")

    grafik_ciz(df, os.path.join(SONUC_DIR, "karsilastirma_grafik.png"))
    mcu, saat, tel = cihaz_onerisi_yaz(
        df, ref, kucuk, ss_ref, ss_kucuk, os.path.join(SONUC_DIR, "cihaz_onerisi.md")
    )
    print("\nCihaz önerileri:")
    for ad, r in [("Mikrodenetleyici", mcu), ("Saat/bileklik", saat), ("Telefon/RPi", tel), ("Bulut", ref)]:
        print(f"  {ad:<17}: {r['model'] if r is not None else '-'}")

    print(f"\nKaydedildi: {SONUC_DIR}/karsilastirma.csv, karsilastirma_grafik.png, "
          f"confusion_referans.png, confusion_kucuk.png, cihaz_onerisi.md")


if __name__ == "__main__":
    main()
