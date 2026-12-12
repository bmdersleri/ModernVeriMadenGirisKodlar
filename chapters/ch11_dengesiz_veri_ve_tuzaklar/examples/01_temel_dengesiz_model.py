# Dosya: 01_temel_dengesiz_model.py
# Amaç: Yüksek doğruluğun azınlık sınıfını gizleyebileceğini göstermek.
# Veri kümesi sentetiktir; dengesizliğin etkisini göstermek için bilerek
# şiddetlendirilmiş bir varyanttır (ana Telco verisinde oran ~%26,5).
# Çıktılar, müşteri kaybı sınıfına göre yorumlanmalıdır.

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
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

temel_model = LogisticRegression(max_iter=1000, random_state=42)
temel_model.fit(egitim_ozellikleri, egitim_hedefi)
tahminler = temel_model.predict(test_ozellikleri)

print("Karışıklık matrisi:")
print(confusion_matrix(test_hedefi, tahminler))
# zero_division=0: hiç pozitif tahmin yoksa kesinlik 0 yazılır (0/0 tanımsızdır).
print(classification_report(test_hedefi, tahminler, digits=3, zero_division=0))