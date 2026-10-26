import pandas as pd
from sklearn.preprocessing import StandardScaler

# Farklı ölçek aralıklarına sahip iki sayısal özellik
ozellikVerisi = pd.DataFrame({
    "hizmetSuresi": [1, 34, 2, 45, 8, 60],
    "aylikFatura": [29.85, 56.95, 42.30, 38.50, 200.00, 70.10],
})
print("Ölçeklenmemiş veri:")
print(ozellikVerisi)

# fit_transform: ortalama/sapma öğrenilir ve dönüşüm uygulanır (YALNIZCA eğitimde)
scaler = StandardScaler()
egitimOlcekli = scaler.fit_transform(ozellikVerisi)
print("\nÖlçeklenmiş veri (ortalama=0, std=1):")
print(pd.DataFrame(egitimOlcekli, columns=ozellikVerisi.columns).round(2))

# Yeni gelen tek bir müşteri: YALNIZCA transform; eğitimden öğrenilen
# istatistik kullanılır
yeniMusteri = pd.DataFrame({"hizmetSuresi": [12], "aylikFatura": [55.00]})
yeniMusteriOlcekli = scaler.transform(yeniMusteri)
print("\nYeni müşterinin ölçeklenmiş hâli:", yeniMusteriOlcekli.round(2))

# Çıktı:
# Ölçeklenmemiş veri:
#    hizmetSuresi  aylikFatura
# 0             1        29.85
# 1            34        56.95
# ...