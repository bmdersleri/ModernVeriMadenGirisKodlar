import pandas as pd
import numpy as np

# Telco churn veri kumesine benzer kucuk bir ornek DataFrame olusturuluyor
musteriVerisi = pd.DataFrame({
    "musteriId": [1, 2, 3, 4, 5, 6],
    "aylikFatura": [29.85, 56.95, np.nan, 42.30, np.nan, 70.10],
    "hizmetSuresi": [1, 34, 2, np.nan, 45, 8],
    "sozlesmeTuru": ["Aylik", "Bir Yillik", "Aylik", None, "Iki Yillik", "Aylik"],
})

# Her sutundaki eksik deger sayisi isna() ve sum() ile hesaplaniyor
eksikSayilari = musteriVerisi.isna().sum()
print("Sutun bazinda eksik deger sayisi:")
print(eksikSayilari)

# Toplam gozlem sayisina oranla eksiklik yuzdesi hesaplaniyor
eksikYuzdesi = (musteriVerisi.isna().sum() / len(musteriVerisi)) * 100
print("\nSutun bazinda eksiklik yuzdesi:")
print(eksikYuzdesi.round(1))

# En az bir eksik deger tasiyan satirlar boolean maskeleme ile filtreleniyor
eksikSatirlar = musteriVerisi[musteriVerisi.isna().any(axis=1)]
print("\nEn az bir eksik deger iceren satirlar:")
print(eksikSatirlar)

# Cikti:
# Sutun bazinda eksik deger sayisi:
# musteriId       0
# aylikFatura     2
# hizmetSuresi    1
# sozlesmeTuru    1
# dtype: int64