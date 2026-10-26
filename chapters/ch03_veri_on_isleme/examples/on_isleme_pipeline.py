import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Sayısal ve kategorik sütunlar içeren, eksik değerler barındıran churn benzeri veri
churnVerisi = pd.DataFrame({
    "aylikFatura": [29.85, 56.95, np.nan, 42.30, 38.50, 200.00, 45.00, 60.20],
    "hizmetSuresi": [1, 34, 2, 45, 8, np.nan, 12, 60],
    "sozlesmeTuru": [
        "Aylık", "Bir Yıllık", "Aylık", None, "İki Yıllık", "Aylık",
        "Aylık", "Bir Yıllık"
    ],
    "churn": [1, 0, 1, 0, 0, 1, 1, 0],
})

ozellikler = churnVerisi.drop(columns=["churn"])
hedefDegisken = churnVerisi["churn"]

# Eğitim-test ayrımı HER ŞEYDEN ÖNCE yapılıyor
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, hedefDegisken, test_size=0.25, random_state=42, stratify=hedefDegisken
)

# Sayısal sütunlar için alt pipeline: önce medyan ile doldur, sonra ölçekle
sayisalPipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Kategorik sütunlar için alt pipeline: önce mod ile doldur, sonra one-hot kodla
kategorikPipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

# ColumnTransformer: her sütun grubuna kendi alt pipeline'ını paralel uygular
onIslemeDonusturucusu = ColumnTransformer(transformers=[
    ("sayisal", sayisalPipeline, ["aylikFatura", "hizmetSuresi"]),
    ("kategorik", kategorikPipeline, ["sozlesmeTuru"]),
])

# fit YALNIZCA eğitim verisinde çağrılıyor
onIslemeDonusturucusu.fit(egitimX)
egitimDonusturulmus = onIslemeDonusturucusu.transform(egitimX)
testDonusturulmus = onIslemeDonusturucusu.transform(testX)  # yalnızca transform

print("Dönüştürülmüş eğitim verisi boyutu:", egitimDonusturulmus.shape)
print("Dönüştürülmüş test verisi boyutu:", testDonusturulmus.shape)

# Çıktı:
# Dönüştürülmüş eğitim verisi boyutu: (6, 4)
# Dönüştürülmüş test verisi boyutu: (2, 4)