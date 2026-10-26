# Dosya: 06_esik_ayari.py
# Amaç: Karar eşiğini test kümesine bakmadan, eğitim kümesinin katlarından seçmek.
# Hedef: ayrılanların en az %70'ini yakalayan en yüksek eşik.
# Seçilen eşik test kümesine yalnızca bir kez uygulanır.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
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
egitim_x, test_x, egitim_y, test_y = train_test_split(
    ozellikler, hedef, test_size=0.30, stratify=hedef, random_state=42
)

# Ağırlıksız model; dengeleme yok, yalnızca eşik ayarlanacak.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
katlama = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kat_disi = cross_val_predict(
    model, egitim_x, egitim_y, cv=katlama, method="predict_proba"
)[:, 1]

print("Eşik  İşaretlenen  Duyarlılık  Kesinlik   (eğitim, kat dışı)")
for esik in [0.50, 0.20, 0.10, 0.06, 0.05]:
    tahmin = (kat_disi >= esik).astype(int)
    print(f"{esik:.2f}  {tahmin.sum():>11d}  {recall_score(egitim_y, tahmin):>10.3f}"
          f"  {precision_score(egitim_y, tahmin, zero_division=0):>8.3f}")

adaylar = np.arange(0.01, 0.51, 0.01)
uygun = [e for e in adaylar if recall_score(egitim_y, kat_disi >= e) >= 0.70]
secilen = max(uygun)

model.fit(egitim_x, egitim_y)
test_tahmin = (model.predict_proba(test_x)[:, 1] >= secilen).astype(int)
print(f"Seçilen eşik: {secilen:.2f}")
print(f"Test: {test_tahmin.sum()} müşteri işaretlendi, "
      f"{int(test_tahmin[test_y.to_numpy() == 1].sum())} / {int(test_y.sum())} ayrılan "
      f"yakalandı")
print(f"Test duyarlılık: {recall_score(test_y, test_tahmin):.3f}, "
      f"kesinlik: {precision_score(test_y, test_tahmin):.3f}")