import joblib
import pandas as pd


class ActivityPredictor:
    """Eğitilmiş HAR modelini yükler ve aktivite tahmini üretir."""

    def __init__(self, model_path):
        paket = joblib.load(model_path)
        self.model = paket["model"]
        self.feature_columns = paket["feature_columns"]

    def tahmin_et(self, features):
        if isinstance(features, list):
            if len(features) != len(self.feature_columns):
                raise ValueError(
                    f"{len(self.feature_columns)} öznitelik bekleniyor, {len(features)} geldi."
                )
        elif isinstance(features, dict):
            eksik = [col for col in self.feature_columns if col not in features]
            if eksik:
                raise ValueError(f"Eksik öznitelik sayısı: {len(eksik)}")
        else:
            raise ValueError("Öznitelikler list veya dict olmalı.")

        X_yeni = pd.DataFrame([features], columns=self.feature_columns)
        tahmin_edilen = str(self.model.predict(X_yeni)[0])
        olasiliklar = self.model.predict_proba(X_yeni)[0]
        guven_yuzde = float(max(olasiliklar)) * 100

        return tahmin_edilen, guven_yuzde
