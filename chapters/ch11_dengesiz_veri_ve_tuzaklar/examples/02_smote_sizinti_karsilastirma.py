# Dosya: 02_smote_sizinti_karsilastirma.py
# Amaç: Hatalı ve doğru SMOTE sıralamasını karşılaştırmak.
# SMOTE yalnızca eğitim kümesinin içinde çalışmalıdır.
# Sızıntılı yolun test kümesi sentetik satırlarla doludur; pozitif oranı da yazılır.

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression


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

# Hatalı sıra: önce bütün veriye SMOTE, sonra bölme.
smote = SMOTE(random_state=42)
hatali_ozellikler, hatali_hedef = smote.fit_resample(ozellikler, hedef)
h_egitim_x, h_test_x, h_egitim_y, h_test_y = train_test_split(
    hatali_ozellikler, hatali_hedef, test_size=0.30, random_state=42
)
hatali_model = LogisticRegression(max_iter=1000).fit(h_egitim_x, h_egitim_y)
hatali_skor = average_precision_score(
    h_test_y, hatali_model.predict_proba(h_test_x)[:, 1]
)

# Doğru sıra: önce katmanlı bölme, SMOTE yalnızca eğitim kümesinde.
egitim_x, test_x, egitim_y, test_y = train_test_split(
    ozellikler, hedef, test_size=0.30, stratify=hedef, random_state=42
)
dogru_egitim_x, dogru_egitim_y = smote.fit_resample(egitim_x, egitim_y)
dogru_model = LogisticRegression(max_iter=1000).fit(dogru_egitim_x, dogru_egitim_y)
dogru_skor = average_precision_score(test_y, dogru_model.predict_proba(test_x)[:, 1])

# Aynı, dokunulmamış 600 müşteride sızıntılı modelin skoru.
ayni_test_skor = average_precision_score(
    test_y, hatali_model.predict_proba(test_x)[:, 1]
)

print(f"Sızıntılı test: {len(h_test_y)} satır, pozitif oranı {h_test_y.mean():.3f}")
print(f"Sızıntısız test: {len(test_y)} satır, pozitif oranı {test_y.mean():.3f}")
print(f"Sızıntılı PR-AUC (kendi testinde): {hatali_skor:.3f}")
print(f"Sızıntısız PR-AUC: {dogru_skor:.3f}")
print(f"Sızıntılı model, sızıntısız testte: {ayni_test_skor:.3f}")