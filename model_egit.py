import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# 1. Veri setini oku (train.csv ve test.csv aynı klasörde olmalı)
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# 2. Denek numarası (subject) ve etiket (Activity) sütunlarını özelliklerden ayır
cikarilacak = ["subject", "Activity"]
feature_columns = [col for col in train_df.columns if col not in cikarilacak]

X_train = train_df[feature_columns]
y_train = train_df["Activity"]

X_test = test_df[feature_columns]
y_test = test_df["Activity"]

print(f"Eğitim verisi: {X_train.shape[0]} satır, {X_train.shape[1]} öznitelik")
print(f"Test verisi  : {X_test.shape[0]} satır, {X_test.shape[1]} öznitelik")

# 3. Modeli eğit (Random Forest)
print("\nModel eğitiliyor, birkaç saniye sürebilir...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Test verisi ile değerlendir
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nTest Doğruluk Oranı (Accuracy): %{acc * 100:.2f}\n")
rapor = classification_report(y_test, y_pred, digits=4)
print("Sınıflandırma Raporu (Precision / Recall / F1):")
print(rapor)

# Metrikleri rapora kolay kopyalamak için metin dosyasına yaz
with open("sonuclar.txt", "w", encoding="utf-8") as f:
    f.write(f"Test Doğruluk Oranı (Accuracy): %{acc * 100:.2f}\n\n")
    f.write(rapor)

# 5. Karmaşıklık matrisini çiz ve kaydet
labels = sorted(y_train.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

fig, ax = plt.subplots(figsize=(9, 7))
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d")
plt.title(f"HAR Karmaşıklık Matrisi (Random Forest - Accuracy: %{acc * 100:.2f})")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

# 6. Eğitilmiş modeli ve sütun sırasını kaydet
joblib.dump(
    {"model": model, "feature_columns": feature_columns},
    "har_model.pkl",
)

print("Kaydedildi: har_model.pkl, confusion_matrix.png, sonuclar.txt")
