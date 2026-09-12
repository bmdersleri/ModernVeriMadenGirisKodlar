# Dosya: 07_05_dbscan_gurultu.py
# Amac: hilal seklindeki sentetik veride K-Means ile DBSCAN'i karsilastirmali incelemek
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Iki ic ice gecmis hilal seklinde sentetik veri uret
hilalVerisi, gercekEtiketler = make_moons(n_samples=300, noise=0.07, random_state=42)
olceklenmisHilal = StandardScaler().fit_transform(hilalVerisi)

# K-Means ile kumeleme dene (basarisiz olmasi beklenen senaryo)
kmeansModeli = KMeans(n_clusters=2, n_init=10, random_state=42)
kmeansEtiketleri = kmeansModeli.fit_predict(olceklenmisHilal)

# DBSCAN ile kumeleme dene (yoğunluk temelli, sekle duyarli degil)
dbscanModeli = DBSCAN(eps=0.3, min_samples=5)
dbscanEtiketleri = dbscanModeli.fit_predict(olceklenmisHilal)

# Gurultu noktalarini say (etiket -1 olanlar)
gurultuSayisi = list(dbscanEtiketleri).count(-1)
kumeSayisiDbscan = len(set(dbscanEtiketleri)) - (1 if -1 in dbscanEtiketleri else 0)
print(
    f"DBSCAN bulunan kume sayisi: {kumeSayisiDbscan}, "
    f"gurultu noktasi sayisi: {gurultuSayisi}"
)
# Cikti: DBSCAN bulunan kume sayisi: 2, gurultu noktasi sayisi: 0

# Iki sonucu yan yana gorsellestir
sekil, eksenler = plt.subplots(1, 2, figsize=(12, 5))
eksenler[0].scatter(
    olceklenmisHilal[:, 0], olceklenmisHilal[:, 1], c=kmeansEtiketleri, cmap="viridis"
)
eksenler[0].set_title("K-Means (basarisiz: dogrusal ayrim varsayimi)")
eksenler[1].scatter(
    olceklenmisHilal[:, 0], olceklenmisHilal[:, 1], c=dbscanEtiketleri, cmap="viridis"
)
eksenler[1].set_title("DBSCAN (basarili: yogunluk temelli ayrim)")
plt.savefig("kmeans_vs_dbscan.png")