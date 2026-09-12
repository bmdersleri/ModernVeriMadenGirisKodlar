# File: OnIslemeMiniUygulama.python
"""Telco churn veri kumesi icin uctan uca on isleme mini uygulamasi."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class ChurnOnIslemeHatti:
    """Eksik veri, aykiri deger, olcekleme ve kodlamayi tek noktada
    birlestiren sinif."""

    def __init__(self, sayisalSutunlar, kategorikSutunlar):
        # Sayisal ve kategorik sutun adlari ayri ayri saklaniyor
        self.sayisalSutunlar = sayisalSutunlar
        self.kategorikSutunlar = kategorikSutunlar
        self.pipeline = None
        self.aykiriSinirlari = {}

    def aykiri_sinirlarini_hesapla(self, egitimVerisi):
        # Her sayisal sutun icin IQR tabanli alt/ust sinirlar egitim
        # verisinden ogreniliyor
        for sutun in self.sayisalSutunlar:
            q1 = egitimVerisi[sutun].quantile(0.25)
            q3 = egitimVerisi[sutun].quantile(0.75)
            iqrDegeri = q3 - q1
            self.aykiriSinirlari[sutun] = (q1 - 1.5 * iqrDegeri, q3 + 1.5 * iqrDegeri)

    def aykirilari_kirp(self, veri):
        # Ogrenilen sinirlarla kirpma (clipping) uygulaniyor, hicbir satir silinmiyor
        veriKopyasi = veri.copy()
        for sutun, (altSinir, ustSinir) in self.aykiriSinirlari.items():
            veriKopyasi[sutun] = veriKopyasi[sutun].clip(lower=altSinir, upper=ustSinir)
        return veriKopyasi

    def pipeline_olustur(self):
        # Sayisal ve kategorik alt pipeline'lar ColumnTransformer icinde birlestiriliyor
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
        # Aykiri sinirlari once ogrenilir, sonra kirpma ve pipeline fit
        # birlikte uygulanir
        self.aykiri_sinirlarini_hesapla(egitimVerisi)
        egitimKirpilmis = self.aykirilari_kirp(egitimVerisi)
        self.pipeline_olustur()
        return self.pipeline.fit_transform(egitimKirpilmis)

    def donustur(self, yeniVeri):
        # Uretim/test verisinde SADECE ogrenilen sinir ve pipeline uygulanir
        yeniVeriKirpilmis = self.aykirilari_kirp(yeniVeri)
        return self.pipeline.transform(yeniVeriKirpilmis)


def main():
    # Eksik deger ve aykiri gozlem barindiran ornek churn veri kumesi
    churnVerisi = pd.DataFrame({
        "aylikFatura": [
            29.85, 56.95, np.nan, 42.30, 38.50, 480.00, 45.00, 60.20, 33.10, 70.00
        ],
        "hizmetSuresi": [1, 34, 2, 45, 8, 60, np.nan, 12, 5, 50],
        "sozlesmeTuru": ["Aylik", "Bir Yillik", "Aylik", None, "Iki Yillik",
                         "Aylik", "Aylik", "Bir Yillik", "Aylik", "Iki Yillik"],
        "churn": [1, 0, 1, 0, 0, 1, 1, 0, 1, 0],
    })

    ozellikler = churnVerisi.drop(columns=["churn"])
    hedefDegisken = churnVerisi["churn"]

    # Eslik ayrimi her seyden once, stratify ile churn orani korunarak yapiliyor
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

    print("Egitim verisi model-hazir boyutu:", egitimDonusturulmus.shape)
    print("Test verisi model-hazir boyutu:", testDonusturulmus.shape)
    print("Ogrenilen aykiri sinirlar:", hat.aykiriSinirlari)


if __name__ == "__main__":
    main()

# Cikti:
# Egitim verisi model-hazir boyutu: (7, 5)
# Test verisi model-hazir boyutu: (3, 5)
# Ogrenilen aykiri sinirlar: {'aylikFatura': (alt_sinir, ust_sinir),
# 'hizmetSuresi': (alt_sinir, ust_sinir)}