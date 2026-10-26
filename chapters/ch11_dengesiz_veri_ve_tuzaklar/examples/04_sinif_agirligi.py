# Dosya: 04_sinif_agirligi.py
# Amaç: Ağırlıksız model, sınıf ağırlığı ve SMOTE'u aynı test kümesinde karşılaştırmak.
# Ağırlık, azınlık sınıfı hatasını daha maliyetli kabul eder; yeni satır üretmez.
# Taban çizgisi: rastgele sıralamanın PR-AUC'si test kümesinin pozitif oranıdır.

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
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
egitim_ozellikleri, test_ozellikleri, egitim_hedefi, test_hedefi = train_test_split(
    ozellikler, hedef, test_size=0.30, stratify=hedef, random_state=42
)

modeller = {
    "Ağırlıksız": LogisticRegression(max_iter=1000, random_state=42),
    "class_weight": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "SMOTE Pipeline": Pipeline(steps=[
        ("olcekleme", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
}

print(f"{'Yaklaşım':<15}{'PR-AUC':>8}{'ROC-AUC':>9}{'Duyarlılık':>12}"
      f"{'Kesinlik':>10}{'İşaretlenen':>13}")
for ad, model in modeller.items():
    model.fit(egitim_ozellikleri, egitim_hedefi)
    olasilik = model.predict_proba(test_ozellikleri)[:, 1]
    tahmin = model.predict(test_ozellikleri)  # varsayılan eşik 0,5
    print(f"{ad:<15}"
          f"{average_precision_score(test_hedefi, olasilik):>8.3f}"
          f"{roc_auc_score(test_hedefi, olasilik):>9.3f}"
          f"{recall_score(test_hedefi, tahmin):>12.3f}"
          f"{precision_score(test_hedefi, tahmin, zero_division=0):>10.3f}"
          f"{int(tahmin.sum()):>13d}")
print(f"Rastgele sıralamanın PR-AUC tabanı: {test_hedefi.mean():.3f}")