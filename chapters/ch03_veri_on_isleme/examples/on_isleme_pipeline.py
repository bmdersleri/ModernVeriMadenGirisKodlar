import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Sayisal ve kategorik sutunlar iceren, eksik degerler barindiran churn benzeri veri
churnVerisi = pd.DataFrame({
    "aylikFatura": [29.85, 56.95, np.nan, 42.30, 38.50, 200.00, 45.00, 60.20],
    "hizmetSuresi": [1, 34, 2, 45, 8, np.nan, 12, 60],
    "sozlesmeTuru": [
        "Aylik", "Bir Yillik", "Aylik", None, "Iki Yillik", "Aylik",
        "Aylik", "Bir Yillik"
    ],
    "churn": [1, 0, 1, 0, 0, 1, 1, 0],
})

ozellikler = churnVerisi.drop(columns=["churn"])
hedefDegisken = churnVerisi["churn"]

# Eslik ayrimi HER SEYDEN ONCE yapiliyor
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, hedefDegisken, test_size=0.25, random_state=42, stratify=hedefDegisken
)

# Sayisal sutunlar icin alt pipeline: once medyan ile doldur, sonra olcekle
sayisalPipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Kategorik sutunlar icin alt pipeline: once mod ile doldur, sonra one-hot kodla
kategorikPipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

# ColumnTransformer: her sutun grubuna kendi alt pipeline'ini paralel uygular
onIslemeDonusturucusu = ColumnTransformer(transformers=[
    ("sayisal", sayisalPipeline, ["aylikFatura", "hizmetSuresi"]),
    ("kategorik", kategorikPipeline, ["sozlesmeTuru"]),
])

# fit SADECE egitim verisinde cagriliyor
onIslemeDonusturucusu.fit(egitimX)
egitimDonusturulmus = onIslemeDonusturucusu.transform(egitimX)
testDonusturulmus = onIslemeDonusturucusu.transform(testX)  # sadece transform

print("Donusturulmus egitim verisi boyutu:", egitimDonusturulmus.shape)
print("Donusturulmus test verisi boyutu:", testDonusturulmus.shape)

# Cikti:
# Donusturulmus egitim verisi boyutu: (6, 4)
# Donusturulmus test verisi boyutu: (2, 4)