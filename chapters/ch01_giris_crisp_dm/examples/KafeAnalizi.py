# File: KafeAnalizi.py
# Satış sütunu güvenli biçimde sayısala dönüştürülür.
# Eksik değerler hesaplamadan önce çıkarılır.
# Yalnızca sınav haftası kayıtları filtrelenir.

import pandas as pd

satisVerisi = pd.DataFrame({"sinav": [True, False, True], "adet": [90, "100", None]})
satisVerisi["adet"] = pd.to_numeric(satisVerisi["adet"], errors="coerce")

sinavVerisi = satisVerisi[satisVerisi["sinav"] == True]
ortalama = sinavVerisi["adet"].dropna().mean()

print(f"Ortalama: {ortalama}")
print("Kayıt sayısı:", len(sinavVerisi))
print("Ortalamaya giren kayıt:", sinavVerisi["adet"].notna().sum())

# Çıktı:
# Ortalama: 90.0
# Kayıt sayısı: 2
# Ortalamaya giren kayıt: 1