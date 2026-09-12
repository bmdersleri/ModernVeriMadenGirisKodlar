import pandas as pd
from sklearn.preprocessing import StandardScaler

# Farkli olcek araliklarina sahip iki sayisal ozellik
ozellikVerisi = pd.DataFrame({
    "hizmetSuresi": [1, 34, 2, 45, 8, 60],
    "aylikFatura": [29.85, 56.95, 42.30, 38.50, 200.00, 70.10],
})
print("Olceklenmemis veri:")
print(ozellikVerisi)

# fit_transform: hem ortalama/sapma ogrenilir hem de donusum uygulanir (SADECE egitimde)
scaler = StandardScaler()
egitimOlcekli = scaler.fit_transform(ozellikVerisi)
print("\nOlceklenmis veri (ortalama=0, std=1):")
print(pd.DataFrame(egitimOlcekli, columns=ozellikVerisi.columns).round(2))

# Yeni gelen tek bir musteri: transform ONLY -- egitimden ogrenilen
# istatistik kullanilir
yeniMusteri = pd.DataFrame({"hizmetSuresi": [12], "aylikFatura": [55.00]})
yeniMusteriOlcekli = scaler.transform(yeniMusteri)
print("\nYeni musterinin olceklenmis hali:", yeniMusteriOlcekli.round(2))

# Cikti:
# Olceklenmemis veri:
#    hizmetSuresi  aylikFatura
# 0             1        29.85
# ...
# Olceklenmis veri (ortalama=0, std=1):
#    hizmetSuresi  aylikFatura
# ...