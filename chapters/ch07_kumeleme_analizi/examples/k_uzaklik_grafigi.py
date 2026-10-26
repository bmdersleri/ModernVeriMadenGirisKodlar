# Dosya: 07_09_k_uzaklik_grafigi.py
# Amaç: DBSCAN için eps değerini k-uzaklık grafiğiyle seçmek
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# DBSCAN örneğindeki veri: 200 hilal noktası + 10 aykırı nokta, ölçeklenmiş
hilalVerisi, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
altSinir = hilalVerisi.min(axis=0) - 0.15
ustSinir = hilalVerisi.max(axis=0) + 0.15
aykiriNoktalar = np.random.RandomState(7).uniform(altSinir, ustSinir, size=(10, 2))
tumVeri = np.vstack([hilalVerisi, aykiriNoktalar])
olceklenmisVeri = StandardScaler().fit_transform(tumVeri)

# min_samples=5 ile tutarlı: her noktanın 5. en yakın komşusuna uzaklığı.
# kneighbors() eğitim verisinde sorgulanınca noktanın kendisi de ilk komşu
# (uzaklık 0) olarak sayılır; DBSCAN'in min_samples tanımı da böyledir.
minOrneklem = 5
komsuluk = NearestNeighbors(n_neighbors=minOrneklem).fit(olceklenmisVeri)
uzakliklar, _ = komsuluk.kneighbors(olceklenmisVeri)
kUzakliklari = np.sort(uzakliklar[:, -1])

print("İlk komşu uzaklığı (noktanın kendisi):", uzakliklar[0, 0])
for yuzdelik in (50, 90, 95, 100):
    print(f"%{yuzdelik} yüzdelik: {np.percentile(kUzakliklari, yuzdelik):.3f}")
# eps=0.3 seçilirse 5. komşusu 0.3'ten uzak olan noktalar çekirdek olamaz
print("eps=0.3 ile çekirdek olamayan nokta sayısı:", int((kUzakliklari > 0.3).sum()))

plt.plot(kUzakliklari)
plt.axhline(y=0.3, color="red", linestyle="--", label="eps = 0.3")
plt.xlabel("Noktalar (5. komşu uzaklığına göre sıralı)")
plt.ylabel("5. en yakın komşuya uzaklık")
plt.title("k-uzaklık grafiği (min_samples=5)")
plt.legend()
plt.savefig("k_uzaklik_grafigi.png", dpi=200, bbox_inches="tight")