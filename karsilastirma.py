"""
Kaynak kısıtlı cihazlar için HAR model karşılaştırması.

Bölüm 1 - Ana karşılaştırma: SVM, MLP(64), RF-100, RF-10, DT-d10, DT-d5
          -> results/karsilastirma.csv
Bölüm 2 - Öznitelik azaltma: RF-100 önem sıralamasına göre ilk 50 / ilk 20 öznitelik
          -> results/ozellik_azaltma.csv

Ölçülenler: test accuracy, macro F1, train accuracy, eğitim süresi, joblib model boyutu,
gömülü boyut tahmini, tek örnek tahmin süresi, öznitelik sayısı.
Mevcut proje dosyalarına (har_model.pkl dahil) dokunulmaz.

Çalıştırma:  python karsilastirma.py
"""

import os
import tempfile
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")  # ekran gerektirmeden PNG üret
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- ayarlar
RS = 42
SONUC_DIR = "results"
ETIKET = "Activity"
DISLANAN = {"subject", ETIKET}  # öznitelik olarak kullanılmayan sütunlar
TAHMIN_TEKRAR = 200  # tek örnek tahmin süresi için tekrar sayısı
REFERANS = "SVM (RBF)"
MAKUL_KAYIP_PUAN = 5.0  # "küçük makul model": referanstan en fazla bu kadar puan kayıp
BUTCE_MCU_KB = 100  # mikrodenetleyici (Cortex-M sınıfı) model bütçesi
BUTCE_SAAT_KB = 2048  # akıllı saat / bileklik model bütçesi
TOP_K = (50, 20)  # öznitelik azaltma deneyleri


def ana_modeller():
    """Bölüm 1'de karşılaştırılan modeller (hepsi random_state=42)."""
    return [
        ("SVM (RBF)", SVC(kernel="rbf", random_state=RS)),
        ("MLP (64)", MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=RS)),
        ("RF-100", RandomForestClassifier(n_estimators=100, random_state=RS)),
        ("RF-10", RandomForestClassifier(n_estimators=10, random_state=RS)),
        ("DT-d10", DecisionTreeClassifier(max_depth=10, random_state=RS)),
        ("DT-d5", DecisionTreeClassifier(max_depth=5, random_state=RS)),
    ]


def azaltma_modelleri(k):
    """Bölüm 2: ilk k öznitelikle eğitilen küçük modeller."""
    return [
        (f"RF-10 top{k}", RandomForestClassifier(n_estimators=10, random_state=RS)),
        (f"DT-d10 top{k}", DecisionTreeClassifier(max_depth=10, random_state=RS)),
    ]


# ---------------------------------------------------------------- veri
def veri_yukle():
    """train/test CSV'lerini okur, sızıntı kontrolü yapar, numpy dizileri döner."""
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    ozellikler = [c for c in train.columns if c not in DISLANAN]

    assert list(train.columns) == list(test.columns), "train/test sütunları farklı"
    ortak = set(train["subject"]) & set(test["subject"])
    assert not ortak, f"Train ve test aynı kişileri içeriyor (sızıntı): {ortak}"

    def ayir(df):
        return df[ozellikler].to_numpy(dtype=np.float64), df[ETIKET].astype(str).to_numpy()

    return (*ayir(train), *ayir(test), ozellikler)


# ---------------------------------------------------------------- ölçümler
def joblib_boyut_kb(model):
    """Modeli sistem temp klasörüne geçici .pkl olarak kaydedip boyutunu ölçer, sonra siler."""
    fd, yol = tempfile.mkstemp(suffix=".pkl")
    os.close(fd)
    try:
        joblib.dump(model, yol)
        return os.path.getsize(yol) / 1024
    finally:
        os.remove(yol)


def gomulu_kb(model):
    """Cihaza aktarılacak çekirdek verinin tahmini boyutu (KB, float32).

    joblib dosyası eğitim artıklarını da içerir (ör. MLP'de Adam optimizer durumu).
      - MLP : ağırlık + bias sayısı x 4 byte
      - SVM : destek vektörleri + dual katsayı + intercept x 4 byte
      - Ağaç: düğüm sayısı x 11 byte (eşik 4 + öznitelik 2 + iki çocuk 2+2 + sınıf 1)
    """
    if isinstance(model, MLPClassifier):
        n = sum(c.size for c in model.coefs_) + sum(b.size for b in model.intercepts_)
        return n * 4 / 1024
    if isinstance(model, SVC):
        n = model.support_vectors_.size + model.dual_coef_.size + model.intercept_.size
        return n * 4 / 1024
    agaclar = getattr(model, "estimators_", [model])
    return sum(a.tree_.node_count for a in agaclar) * 11 / 1024


def tek_ornek_ms(model, X):
    """Tek satırlık tahminin ortalama süresi (ms), TAHMIN_TEKRAR tekrar."""
    model.predict(X[:1])  # ısınma
    toplam = 0.0
    for i in range(TAHMIN_TEKRAR):
        ornek = X[i % len(X)].reshape(1, -1)
        t0 = time.perf_counter()
        model.predict(ornek)
        toplam += time.perf_counter() - t0
    return toplam / TAHMIN_TEKRAR * 1000


def egit_ve_olc(ad, model, X_tr, y_tr, X_te, y_te):
    """Modeli eğitir, tüm metrikleri ölçer; (satır, eğitilmiş model, test tahmini) döner."""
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
        "boyut_kb": joblib_boyut_kb(model),
        "gomulu_kb_tahmini": gomulu_kb(model),
        "tahmin_ms": tek_ornek_ms(model, X_te),
    }
    print(f"  {ad:<14} acc=%{satir['accuracy']:6.2f}  {satir['boyut_kb']:9.1f} KB", flush=True)
    return satir, model, y_pred


def deney_calistir(modeller, X_tr, y_tr, X_te, y_te):
    """Bir model listesini çalıştırır; tablo, modeller ve tahminler döner."""
    satirlar, egitilmis, tahminler = [], {}, {}
    for ad, model in modeller:
        satir, egitilmis[ad], tahminler[ad] = egit_ve_olc(ad, model, X_tr, y_tr, X_te, y_te)
        satirlar.append(satir)
    return pd.DataFrame(satirlar), egitilmis, tahminler


# ---------------------------------------------------------------- terminal çıktısı
def tablo_yazdir(df, ref_acc, baslik):
    """Okunaklı özet tablo; Δacc referans modele göre puan farkıdır."""
    print(f"\n{baslik}")
    print("=" * 104)
    print(
        f"{'Model':<14} {'Özn.':>5} {'Acc %':>7} {'F1 %':>7} {'Train %':>8} {'Eğitim s':>9} "
        f"{'Boyut KB':>10} {'Gömülü KB*':>11} {'Tahmin ms':>10} {'Δacc':>7}"
    )
    print("-" * 104)
    for _, r in df.iterrows():
        print(
            f"{r['model']:<14} {r['oznitelik']:>5} {r['accuracy']:7.2f} {r['macro_f1']:7.2f} "
            f"{r['train_accuracy']:8.2f} {r['egitim_s']:9.2f} {r['boyut_kb']:10.1f} "
            f"{r['gomulu_kb_tahmini']:11.1f} {r['tahmin_ms']:10.3f} {r['accuracy'] - ref_acc:+7.2f}"
        )
    print("=" * 104)


def kontrolleri_yazdir(df):
    """Şüpheli sonuç kontrolleri (sızıntı, ezber, önceki eğitimle tutarlılık)."""
    print("\nKontroller:")
    print("  Train/test kişileri ayrık (subject bazlı bölme): evet")
    supheli = df[df["accuracy"] >= 99.5]["model"].tolist()
    print(f"  Şüpheli yüksek (%99.5+) test accuracy: {supheli or 'yok'}")
    ezber = df[df["train_accuracy"] >= 99.9]["model"].tolist()
    print(f"  Train'de ~%100 (ezber, test %'si makul): {ezber}")
    rf100 = df.loc[df["model"] == "RF-100", "accuracy"].iloc[0]
    print(f"  RF-100 accuracy %{rf100:.2f} (sonuclar.txt'teki önceki eğitim: %92.60)")


# ---------------------------------------------------------------- grafikler
def confusion_ciz(y_te, y_pred, etiketler, baslik, dosya):
    """Karmaşıklık matrisini PNG olarak kaydeder ve matrisi döner."""
    cm = confusion_matrix(y_te, y_pred, labels=etiketler)
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(cm, display_labels=etiketler).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False
    )
    ax.set_title(baslik)
    fig.tight_layout()
    fig.savefig(os.path.join(SONUC_DIR, dosya), dpi=150)
    plt.close(fig)
    return cm


def grafik_ciz(ana, azaltma):
    """Accuracy - model boyutu (log) grafiği; azaltma deneyleri üçgen işaretli."""
    renkler = {"SVM": "#d62728", "MLP": "#9467bd", "RF": "#2ca02c", "DT": "#1f77b4"}
    fig, ax = plt.subplots(figsize=(11, 7))
    for df, isaret in ((ana, "o"), (azaltma, "^")):
        for _, r in df.iterrows():
            renk = next(v for k, v in renkler.items() if r["model"].startswith(k))
            ax.scatter(r["boyut_kb"], r["accuracy"], s=70, marker=isaret,
                       color=renk, edgecolor="black", zorder=3)
            ax.annotate(r["model"], (r["boyut_kb"], r["accuracy"]),
                        textcoords="offset points", xytext=(7, 4), fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Model boyutu (KB, joblib, log ölçek)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("HAR: Accuracy - Model Boyutu Dengesi (▲ = öznitelik azaltma)")
    ax.grid(True, which="both", alpha=0.3)
    alt = ax.get_ylim()[0]
    for x, stil, metin in ((BUTCE_MCU_KB, "--", "MCU bütçesi (100 KB)"),
                           (BUTCE_SAAT_KB, ":", "saat bütçesi (2 MB)")):
        ax.axvline(x, color="gray", ls=stil, lw=1)
        ax.text(x, alt, f" {metin}", fontsize=8, va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(SONUC_DIR, "karsilastirma_grafik.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- cihaz önerisi
def en_iyi(df, butce_kb=None, sutun="boyut_kb"):
    """Bütçeye sığan modeller arasında en yüksek accuracy'li satırı döner (yoksa None)."""
    aday = df if butce_kb is None else df[df[sutun] <= butce_kb]
    if aday.empty:
        return None
    return aday.sort_values(["accuracy", "boyut_kb"], ascending=[False, True]).iloc[0]


def ozet_metin(r):
    return (f"**{r['model']}** — accuracy %{r['accuracy']:.2f}, macro F1 %{r['macro_f1']:.2f}, "
            f"{r['boyut_kb']:.1f} KB, {r['oznitelik']} öznitelik, tek tahmin {r['tahmin_ms']:.3f} ms")


def fark_metin(r, ref):
    """Referansa göre accuracy farkını ve boyut oranını cümle olarak yazar."""
    fark = r["accuracy"] - ref["accuracy"]
    yon = f"{fark:.2f} puan daha iyi" if fark >= 0 else f"{-fark:.2f} puan kayıp"
    return f"referansa göre {yon}, {ref['boyut_kb'] / r['boyut_kb']:.0f} kat daha küçük"


def mcu_bolumu(ana, ref):
    mcu = en_iyi(ana, BUTCE_MCU_KB)
    satirlar = [f"## Mikrodenetleyici (KB seviyesi RAM, bütçe ≤ {BUTCE_MCU_KB} KB)"]
    if mcu is None:
        return satirlar + ["- Bütçeye sığan model yok."], None
    satirlar += [
        f"- Öneri: {ozet_metin(mcu)}.",
        f"- Gerekçe: Bütçeye sığan en isabetli model; {fark_metin(mcu, ref)}. Ancak MCU'nun "
        f"{mcu['oznitelik']} özniteliği ham sinyalden hesaplaması gerekir.",
    ]
    alt = en_iyi(ana, BUTCE_MCU_KB, sutun="gomulu_kb_tahmini")
    if alt is not None and alt["model"] != mcu["model"]:
        satirlar.append(
            f"- Not: Yalnızca çıkarım verisi (float32) sayılırsa **{alt['model']}** "
            f"~{alt['gomulu_kb_tahmini']:.0f} KB'a iner ve %{alt['accuracy']:.2f} ile bütçeye "
            f"girer (joblib: {alt['boyut_kb']:.0f} KB); C dizisine aktarılırsa daha iyi seçenektir."
        )
    return satirlar, mcu


def azaltma_bolumu(azaltma):
    satirlar = ["## Öznitelik azaltma (ayrıntı: ozellik_azaltma.csv)"]
    for _, r in azaltma.iterrows():
        satirlar.append(f"- {ozet_metin(r)}.")
    satirlar += [
        "- Ağaçlarda dosya boyutunu öznitelik sayısı değil düğüm sayısı belirler; bu yüzden "
        "boyut neredeyse değişmez.",
        "- RF-100 önem sıralamasının başını birbiriyle çok ilişkili yerçekimi/açı "
        "öznitelikleri tutar; ilk 20'de hareket dinamiği azaldığı için yürüme sınıfları "
        "zayıflar. Kazanç boyutta değil, cihazda hesaplanan öznitelik sayısındadır.",
    ]
    return satirlar


def cihaz_onerisi_yaz(ana, azaltma, ref, kucuk, ss_ref, ss_kucuk):
    """results/cihaz_onerisi.md dosyasını sonuçlardan üretir; seçimleri döner."""
    mcu_satir, mcu = mcu_bolumu(ana, ref)
    saat, tel = en_iyi(ana, BUTCE_SAAT_KB), en_iyi(ana)
    satirlar = [
        "# Cihaz Sınıfına Göre Model Önerisi",
        "",
        "Bu dosya `karsilastirma.py` tarafından `results/karsilastirma.csv` sonuçlarından "
        "otomatik üretilmiştir. Boyutlar joblib dosya boyutudur; C koduna veya ağırlık "
        "dizisine dönüştürülmüş model genelde daha küçüktür (üst sınır kabul edin).",
        "",
        f"Referans (güçlü) model: {ozet_metin(ref)}.",
        "",
        *mcu_satir,
        "",
        f"## Akıllı saat / bileklik (bütçe ≤ {BUTCE_SAAT_KB // 1024} MB)",
        f"- Öneri: {ozet_metin(saat)}.",
        f"- Gerekçe: Bu bütçedeki en yüksek accuracy; {fark_metin(saat, ref)}, tahmin süresi "
        "pil açısından önemsiz.",
        "",
        "## Telefon / Raspberry Pi (MB seviyesi bellek, boyut kısıtı pratikte yok)",
        f"- Öneri: {ozet_metin(tel)}.",
        "- Gerekçe: Tüm modeller sığar; en yüksek accuracy seçilir, tahmin süresi gerçek "
        "zamanlı akış için yeterli.",
        "",
        "## Bulut",
        f"- Öneri: {ozet_metin(ref)} (ya da yukarıdaki en iyi model).",
        "- Gerekçe: Bellek/enerji kısıtı yok, paketler toplu tahmin edilebilir; bedeli ağ "
        "gecikmesi ve sürekli bağlantı ihtiyacıdır.",
        "",
        *azaltma_bolumu(azaltma),
        "",
        "## SITTING / STANDING karışıklığı",
        f"- Referans modelde SITTING→STANDING {ss_ref[0]}, STANDING→SITTING {ss_ref[1]} hata.",
        f"- Küçük modelde ({kucuk['model']}) SITTING→STANDING {ss_kucuk[0]}, "
        f"STANDING→SITTING {ss_kucuk[1]} hata.",
        "",
    ]
    with open(os.path.join(SONUC_DIR, "cihaz_onerisi.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))
    return mcu, saat, tel


def sit_stand_hata(cm, etiketler):
    """(SITTING→STANDING, STANDING→SITTING) hata sayıları."""
    i, j = etiketler.index("SITTING"), etiketler.index("STANDING")
    return int(cm[i, j]), int(cm[j, i])


# ---------------------------------------------------------------- ana akış
def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    os.makedirs(SONUC_DIR, exist_ok=True)

    X_tr, y_tr, X_te, y_te, ozellikler = veri_yukle()
    print(f"Eğitim: {X_tr.shape}, Test: {X_te.shape} (subject ve {ETIKET} öznitelik değil)")

    # Bölüm 1: ana karşılaştırma (561 öznitelik)
    print("\nBölüm 1 - Ana karşılaştırma (561 öznitelik):")
    ana, modeller, tahminler = deney_calistir(ana_modeller(), X_tr, y_tr, X_te, y_te)
    ana.round(4).to_csv(os.path.join(SONUC_DIR, "karsilastirma.csv"), index=False)

    # Bölüm 2: öznitelik azaltma (önem sıralaması yalnızca train ile öğrenilen RF-100'den)
    sira = np.argsort(modeller["RF-100"].feature_importances_)[::-1]
    print(f"\nBölüm 2 - Öznitelik azaltma (ilk 5: {[ozellikler[i] for i in sira[:5]]}):")
    parcalar = []
    for k in TOP_K:
        idx = sira[:k]
        df_k, _, _ = deney_calistir(azaltma_modelleri(k), X_tr[:, idx], y_tr, X_te[:, idx], y_te)
        parcalar.append(df_k)
    azaltma = pd.concat(parcalar, ignore_index=True)
    azaltma.round(4).to_csv(os.path.join(SONUC_DIR, "ozellik_azaltma.csv"), index=False)

    ref = ana[ana["model"] == REFERANS].iloc[0]
    tablo_yazdir(ana, ref["accuracy"], "ANA KARŞILAŞTIRMA")
    tablo_yazdir(azaltma, ref["accuracy"], "ÖZNİTELİK AZALTMA")
    print("Boyut KB = joblib dosyası. *Gömülü KB = çıkarım verisinin float32 tahmini (gomulu_kb).")
    kontrolleri_yazdir(pd.concat([ana, azaltma]))

    # Küçük makul model: referanstan ≤ MAKUL_KAYIP_PUAN kayıplı en küçük ana model
    makul = ana[ana["accuracy"] >= ref["accuracy"] - MAKUL_KAYIP_PUAN]
    kucuk = makul.sort_values("boyut_kb").iloc[0]
    print(f"\nKüçük makul model: {kucuk['model']} — %{kucuk['accuracy']:.2f}, "
          f"{kucuk['boyut_kb']:.1f} KB ({ref['boyut_kb'] / kucuk['boyut_kb']:.0f}x küçük)")

    # Karmaşıklık matrisleri ve SITTING/STANDING hataları
    etiketler = sorted(np.unique(y_tr))
    cm_ref = confusion_ciz(y_te, tahminler[REFERANS], etiketler,
                           f"Referans: {REFERANS} (acc %{ref['accuracy']:.2f}, {ref['boyut_kb']:.0f} KB)",
                           "confusion_referans.png")
    cm_kucuk = confusion_ciz(y_te, tahminler[kucuk["model"]], etiketler,
                             f"Küçük: {kucuk['model']} (acc %{kucuk['accuracy']:.2f}, {kucuk['boyut_kb']:.0f} KB)",
                             "confusion_kucuk.png")
    ss_ref, ss_kucuk = sit_stand_hata(cm_ref, etiketler), sit_stand_hata(cm_kucuk, etiketler)
    print(f"SITTING↔STANDING hataları (SIT→STA, STA→SIT)  referans: {ss_ref}  küçük: {ss_kucuk}")

    grafik_ciz(ana, azaltma)
    mcu, saat, tel = cihaz_onerisi_yaz(ana, azaltma, ref, kucuk, ss_ref, ss_kucuk)
    print("\nCihaz önerileri:")
    for ad, r in (("Mikrodenetleyici", mcu), ("Saat/bileklik", saat),
                  ("Telefon/RPi", tel), ("Bulut", ref)):
        print(f"  {ad:<17}: {r['model'] if r is not None else '-'}")
    print(f"\nKaydedildi: {SONUC_DIR}/ karsilastirma.csv, ozellik_azaltma.csv, "
          "karsilastirma_grafik.png, confusion_referans.png, confusion_kucuk.png, cihaz_onerisi.md")


if __name__ == "__main__":
    main()
