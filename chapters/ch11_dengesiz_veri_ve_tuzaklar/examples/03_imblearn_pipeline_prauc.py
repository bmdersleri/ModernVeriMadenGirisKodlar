# Dosya: 03_imblearn_pipeline_prauc.py
# Amaç: Ölçekleme, SMOTE ve modeli sızıntısız Pipeline içinde çalıştırmak.
# Çapraz doğrulama her katta SMOTE'u yalnız eğitim parçasına uygular.
# Kat skorları, tek bölmenin ne kadar oynak olabileceğini gösterir.

from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic_severe.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
sayisal = veri[["tenure", "MonthlyCharges", "TotalCharges"]]
kategorik = pd.get_dummies(
    veri[["Contract", "InternetService", "TeknikDestek"]], drop_first=True
)
ozellikler = pd.concat([sayisal, kategorik], axis=1)

guvenilir_pipeline = Pipeline(steps=[
    ("olcekleme", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

katlama = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
prauc_skorlari = cross_val_score(
    guvenilir_pipeline, ozellikler, hedef,
    scoring="average_precision", cv=katlama
)

print("Kat PR-AUC:", prauc_skorlari.round(3))
print(f"Ortalama PR-AUC: {prauc_skorlari.mean():.3f}")
print(f"Standart sapma: {prauc_skorlari.std():.3f}")