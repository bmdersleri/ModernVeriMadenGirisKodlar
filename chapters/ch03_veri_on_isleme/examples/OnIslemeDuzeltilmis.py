# File: OnIslemeDuzeltilmis.py
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


churnVerisi = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))

# Kitabın sentetik CSV'sinde eksik hücre yoktur; alıştırma için tenure
# sütununa bilerek 100 eksik değer ekleniyor
rng = np.random.default_rng(42)
eksikSatirlar = rng.choice(len(churnVerisi), size=100, replace=False)
churnVerisi["tenure"] = churnVerisi["tenure"].astype(float)
churnVerisi.loc[eksikSatirlar, "tenure"] = np.nan

# Önce özellik/hedef ayrımı, sonra eğitim/test ayrımı; ölçekleme HENÜZ yapılmıyor
ozellikler = churnVerisi.drop(columns=["customerID", "Churn"])
hedefDegisken = churnVerisi["Churn"]

egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, hedefDegisken, test_size=0.25, random_state=42, stratify=hedefDegisken
)

# Eksiklik kontrolü isna() ile yapılıyor
eksikSayisi = egitimX["tenure"].isna().sum()
print("Eğitimdeki eksik tenure sayısı:", eksikSayisi)

# Imputer yalnızca eğitimde fit ediliyor, testte transform
imputer = SimpleImputer(strategy="mean")
egitimX["tenure"] = imputer.fit_transform(egitimX[["tenure"]]).ravel()
testX["tenure"] = imputer.transform(testX[["tenure"]]).ravel()
print("Eğitimden öğrenilen tenure ortalaması:", imputer.statistics_.round(2))

# Aykırı değer sınırları ölçeklemeden ÖNCE, ham değerler üzerinde ve
# yalnızca eğitim verisinden öğreniliyor: Q3 + 1.5 x IQR
q1 = egitimX["MonthlyCharges"].quantile(0.25)
q3 = egitimX["MonthlyCharges"].quantile(0.75)
iqrDegeri = q3 - q1
altSinir = q1 - 1.5 * iqrDegeri
ustSinir = q3 + 1.5 * iqrDegeri
print(f"MonthlyCharges sınırları: {altSinir:.2f} - {ustSinir:.2f}")

# Sınırlar kullanılıyor: iki kümede de aynı eğitim sınırlarıyla kırpma
disarida = ((egitimX["MonthlyCharges"] < altSinir)
            | (egitimX["MonthlyCharges"] > ustSinir)).sum()
print("Eğitimde sınır dışındaki gözlem sayısı:", disarida)
egitimX["MonthlyCharges"] = egitimX["MonthlyCharges"].clip(altSinir, ustSinir)
testX["MonthlyCharges"] = testX["MonthlyCharges"].clip(altSinir, ustSinir)

# OneHotEncoder'a iki boyutlu girdi (çift köşeli parantez) veriliyor
encoder = OneHotEncoder(handle_unknown="ignore")
egitimKodlu = encoder.fit_transform(egitimX[["Contract"]])
testKodlu = encoder.transform(testX[["Contract"]])
print("Contract kategorileri:", list(encoder.categories_[0]))

# Ölçekleme EN SONDA, yalnızca eğitimde fit edilerek uygulanıyor
scaler = StandardScaler()
egitimX["MonthlyCharges"] = scaler.fit_transform(egitimX[["MonthlyCharges"]]).ravel()
testX["MonthlyCharges"] = scaler.transform(testX[["MonthlyCharges"]]).ravel()
print("Eğitim/test boyutu:", egitimX.shape, testX.shape)

# Çıktı:
# Eğitimdeki eksik tenure sayısı: 74
# Eğitimden öğrenilen tenure ortalaması: [36.83]
# MonthlyCharges sınırları: 12.55 - 142.92
# Eğitimde sınır dışındaki gözlem sayısı: 0
# Contract kategorileri: ['Month-to-month', 'One year', 'Two year']
# Eğitim/test boyutu: (1500, 6) (500, 6)