# Dosya: ch11_sinif_agirligi.py
# Amaç: SMOTE yerine sınıf ağırlığıyla temel karşılaştırma yapmak.
# Ağırlık, azınlık sınıfı hatasını daha maliyetli kabul eder.
# Çıktı: Recall artabilir; precision düşebilir.

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split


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

agirlikli_model = LogisticRegression(
    class_weight="balanced", max_iter=1000, random_state=42
)
agirlikli_model.fit(egitim_ozellikleri, egitim_hedefi)
agirlikli_olasiliklar = agirlikli_model.predict_proba(test_ozellikleri)[:, 1]

from sklearn.metrics import average_precision_score
agirlikli_prauc = average_precision_score(test_hedefi, agirlikli_olasiliklar)

print(f"Ağırlıklı model PR-AUC: {agirlikli_prauc:.3f}")
# Çıktı: Ağırlıklı model PR-AUC: 0.xxx