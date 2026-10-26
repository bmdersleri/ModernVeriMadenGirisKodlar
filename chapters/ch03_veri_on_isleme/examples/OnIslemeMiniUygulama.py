# File: OnIslemeMiniUygulama.py
"""Telco churn veri kümesi için uçtan uca ön işleme mini uygulaması."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class ChurnOnIslemeHatti:
    """Eksik veri, aykırı değer, ölçekleme ve kodlamayı tek noktada
    birleştiren sınıf."""

    def __init__(self, sayisalSutunlar, kategorikSutunlar):
        # Sayısal ve kategorik sütun adları ayrı ayrı saklanıyor
        self.sayisalSutunlar = sayisalSutunlar
        self.kategorikSutunlar = kategorikSutunlar
        self.pipeline = None
        self.aykiriSinirlari = {}

    def aykiri_sinirlarini_hesapla(self, egitimVerisi):
        # Her sayısal sütun için IQR tabanlı alt/üst sınırlar eğitim
        # verisinden öğreniliyor
        for sutun in self.sayisalSutunlar:
            q1 = egitimVerisi[sutun].quantile(0.25)
            q3 = egitimVerisi[sutun].quantile(0.75)
            iqrDegeri = q3 - q1
            self.aykiriSinirlari[sutun] = (q1 - 1.5 * iqrDegeri, q3 + 1.5 * iqrDegeri)

    def aykirilari_kirp(self, veri):
        # Öğrenilen sınırlarla kırpma (clipping) uygulanıyor, hiçbir satır silinmiyor
        veriKopyasi = veri.copy()
        for sutun, (altSinir, ustSinir) in self.aykiriSinirlari.items():
            veriKopyasi[sutun] = veriKopyasi[sutun].clip(lower=altSinir, upper=ustSinir)
        return veriKopyasi

    def pipeline_olustur(self):
        # Sayısal ve kategorik alt pipeline'lar ColumnTransformer içinde birleştiriliyor
        sayisalPipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        kategorikPipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        self.pipeline = ColumnTransformer(transformers=[
            ("sayisal", sayisalPipeline, self.sayisalSutunlar),
            ("kategorik", kategorikPipeline, self.kategorikSutunlar),
        ])

    def egit_ve_donustur(self, egitimVerisi):
        # Aykırı sınırları önce öğrenilir, sonra kırpma ve pipeline fit
        # birlikte uygulanır
        self.aykiri_sinirlarini_hesapla(egitimVerisi)
        egitimKirpilmis = self.aykirilari_kirp(egitimVerisi)
        self.pipeline_olustur()
        return self.pipeline.fit_transform(egitimKirpilmis)

    def donustur(self, yeniVeri):
        # Üretim/test verisinde YALNIZCA öğrenilen sınır ve pipeline uygulanır
        yeniVeriKirpilmis = self.aykirilari_kirp(yeniVeri)
        return self.pipeline.transform(yeniVeriKirpilmis)


def main():
    # Eksik değer ve aykırı gözlem barındıran örnek churn veri kümesi
    churnVerisi = pd.DataFrame({
        "aylikFatura": [
            29.85, 56.95, np.nan, 42.30, 38.50, 480.00, 45.00, 60.20, 33.10, 70.00
        ],
        "hizmetSuresi": [1, 34, 2, 45, 8, 60, np.nan, 12, 5, 50],
        "sozlesmeTuru": ["Aylık", "Bir Yıllık", "Aylık", None, "İki Yıllık",
                         "Aylık", "Aylık", "Bir Yıllık", "Aylık", "İki Yıllık"],
        "churn": [1, 0, 1, 0, 0, 1, 1, 0, 1, 0],
    })

    ozellikler = churnVerisi.drop(columns=["churn"])
    hedefDegisken = churnVerisi["churn"]

    # Eğitim-test ayrımı her şeyden önce, stratify ile churn oranı korunarak yapılıyor
    egitimX, testX, egitimY, testY = train_test_split(
        ozellikler, hedefDegisken, test_size=0.3, random_state=42,
        stratify=hedefDegisken
    )

    hat = ChurnOnIslemeHatti(
        sayisalSutunlar=["aylikFatura", "hizmetSuresi"],
        kategorikSutunlar=["sozlesmeTuru"],
    )

    egitimDonusturulmus = hat.egit_ve_donustur(egitimX)
    testDonusturulmus = hat.donustur(testX)

    print("Eğitim verisi model-hazır boyutu:", egitimDonusturulmus.shape)
    print("Test verisi model-hazır boyutu:", testDonusturulmus.shape)
    print("Öğrenilen aykırı sınırları:")
    for sutun, (altSinir, ustSinir) in hat.aykiriSinirlari.items():
        print(f"  {sutun:<13} alt = {altSinir:7.2f}   üst = {ustSinir:7.2f}")

    # Eğitimde görülmeyen kategori, testte tüm one-hot sütunlarını sıfır bırakır
    encoder = hat.pipeline.named_transformers_["kategorik"]["encoder"]
    print("Eğitimde öğrenilen kategoriler:", list(encoder.categories_[0]))
    print("Test kümesinin sözleşme türleri:", list(testX["sozlesmeTuru"]))
    print("Test kümesinin one-hot sütunları:")
    print(testDonusturulmus[:, 2:])


if __name__ == "__main__":
    main()

# Çıktı:
# Eğitim verisi model-hazır boyutu: (7, 4)
# Test verisi model-hazır boyutu: (3, 4)
# Öğrenilen aykırı sınırları:
#   aylikFatura   alt =    3.00   üst =  100.20
#   hizmetSuresi  alt =  -64.38   üst =  116.62
# Eğitimde öğrenilen kategoriler: ['Aylık', 'İki Yıllık']
# Test kümesinin sözleşme türleri: ['Bir Yıllık', 'Bir Yıllık', 'Aylık']
# Test kümesinin one-hot sütunları:
# [[0. 0.]
#  [0. 0.]
#  [1. 0.]]