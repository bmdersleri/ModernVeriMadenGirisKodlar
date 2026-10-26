# CODE_META: id=ch02-01, validation_mode=runnable
# File: 01_veri_kumesini_tanima.py

import pandas as pd

# Öğrenci başarı verisi doğrudan sözlükten oluşturulur.
# Her satır bir öğrenciyi, her sütun bir özelliği temsil eder.
# Eksik çalışma saati değeri bilinçli olarak eklenmiştir.
ogrenci_verisi = pd.DataFrame({
    "ogrenci_adi": ["Elif", "Yasemin", "İsmail", "Bahar", "Deniz"],
    "bolum": ["Bilgisayar", "Bilgisayar", "Elektrik", "Elektrik", "Bilgisayar"],
    "calisma_saati": [18, 12, None, 25, 8],
    "devamsizlik_gunu": [2, 5, 7, 1, 10],
    "sinav_notu": [88, 74, 69, 95, 58]
})

print("İlk üç kayıt:")
print(ogrenci_verisi.head(3))

print("\nVeri türleri:")
print(ogrenci_verisi.dtypes)

print("\nEksik değer sayıları:")
print(ogrenci_verisi.isnull().sum())

print("\nSayısal özet:")
print(ogrenci_verisi.describe())

basarili_ogrenciler = ogrenci_verisi[
    ogrenci_verisi["sinav_notu"] >= 70
]
print("\nBaşarılı öğrenci sayısı:", len(basarili_ogrenciler))

# Çıktı: Eksik çalışma saati sayısı 1, başarılı öğrenci sayısı 3 olur.