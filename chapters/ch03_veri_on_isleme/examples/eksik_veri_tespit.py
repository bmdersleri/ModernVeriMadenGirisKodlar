import pandas as pd
import numpy as np

# Telco churn veri kümesine benzer küçük bir örnek DataFrame oluşturuluyor
musteriVerisi = pd.DataFrame({
    "musteriId": [1, 2, 3, 4, 5, 6],
    "aylikFatura": [29.85, 56.95, np.nan, 42.30, np.nan, 70.10],
    "hizmetSuresi": [1, 34, 2, np.nan, 45, 8],
    "sozlesmeTuru": ["Aylık", "Bir Yıllık", "Aylık", None, "İki Yıllık", "Aylık"],
})

# Her sütundaki eksik değer sayısı isna() ve sum() ile hesaplanıyor
eksikSayilari = musteriVerisi.isna().sum()
print("Sütun bazında eksik değer sayısı:")
print(eksikSayilari)

# Toplam gözlem sayısına oranla eksiklik yüzdesi hesaplanıyor
eksikYuzdesi = (musteriVerisi.isna().sum() / len(musteriVerisi)) * 100
print("\nSütun bazında eksiklik yüzdesi:")
print(eksikYuzdesi.round(1))

# En az bir eksik değer taşıyan satırlar boolean maskeleme ile filtreleniyor
eksikSatirlar = musteriVerisi[musteriVerisi.isna().any(axis=1)]
print("\nEn az bir eksik değer içeren satırlar:")
print(eksikSatirlar)

# Çıktı:
# Sütun bazında eksik değer sayısı:
# musteriId       0
# aylikFatura     2
# hizmetSuresi    1
# sozlesmeTuru    1
# dtype: int64
# ...