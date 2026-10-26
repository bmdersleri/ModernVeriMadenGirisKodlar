# Dosya: 07_05_dbscan_gurultu.py
# Amaç: hilal biçimli, dağınık aykırı noktalar içeren veride K-Means ile DBSCAN'i
# karşılaştırmak ve DBSCAN'in gürültüyü nasıl ayırdığını görmek
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# İki iç içe hilal (200 nokta) + hilallerin çevresine düzgün dağılmış 10 aykırı nokta
hilalVerisi, gercekEtiketler = make_moons(n_samples=200, noise=0.08, random_state=42)
altSinir = hilalVerisi.min(axis=0) - 0.15
ustSinir = hilalVerisi.max(axis=0) + 0.15
aykiriNoktalar = np.random.RandomState(7).uniform(altSinir, ustSinir, size=(10, 2))
tumVeri = np.vstack([hilalVerisi, aykiriNoktalar])
olceklenmisVeri = StandardScaler().fit_transform(tumVeri)

# K-Means ile kümeleme (başarısız olması beklenen senaryo)
kmeansModeli = KMeans(n_clusters=2, n_init=10, random_state=42)
kmeansEtiketleri = kmeansModeli.fit_predict(olceklenmisVeri)

# DBSCAN ile kümeleme (yoğunluk temelli, küme şekli varsaymaz)
dbscanModeli = DBSCAN(eps=0.3, min_samples=5)
dbscanEtiketleri = dbscanModeli.fit_predict(olceklenmisVeri)

# Nokta türlerini say: çekirdek, sınır (kümede ama çekirdek değil), gürültü (-1)
cekirdekMi = np.zeros(len(olceklenmisVeri), dtype=bool)
cekirdekMi[dbscanModeli.core_sample_indices_] = True
gurultuMu = dbscanEtiketleri == -1
kumeSayisi = len(set(dbscanEtiketleri)) - (1 if gurultuMu.any() else 0)
print(f"DBSCAN küme sayısı: {kumeSayisi}")
print(f"Çekirdek: {cekirdekMi.sum()}, sınır: {(~cekirdekMi & ~gurultuMu).sum()}, "
      f"gürültü: {gurultuMu.sum()}")
print("Gürültü sayılan 10 aykırı noktadan:", int(gurultuMu[200:].sum()))

# Silhouette (etiketsiz) ile ARI (gerçek hilal etiketleriyle) aynı şeyi söylüyor mu?
silKmeans = silhouette_score(olceklenmisVeri, kmeansEtiketleri)
silDbscan = silhouette_score(olceklenmisVeri[~gurultuMu], dbscanEtiketleri[~gurultuMu])
ariKmeans = adjusted_rand_score(gercekEtiketler, kmeansEtiketleri[:200])
ariDbscan = adjusted_rand_score(gercekEtiketler, dbscanEtiketleri[:200])
print(f"Silhouette  K-Means: {silKmeans:.3f}  DBSCAN (gürültüsüz): {silDbscan:.3f}")
print(f"ARI         K-Means: {ariKmeans:.3f}  DBSCAN: {ariDbscan:.3f}")
# Çıktı: DBSCAN küme sayısı: 2
# Çıktı: Çekirdek: 191, sınır: 8, gürültü: 11
# Çıktı: Gürültü sayılan 10 aykırı noktadan: 5
# Çıktı: Silhouette  K-Means: 0.487  DBSCAN (gürültüsüz): 0.385
# Çıktı: ARI         K-Means: 0.446  DBSCAN: 0.942

# İki sonucu yan yana görselleştir (DBSCAN'de gürültü gri ×)
sekil, eksenler = plt.subplots(1, 2, figsize=(12, 5))
eksenler[0].scatter(olceklenmisVeri[:, 0], olceklenmisVeri[:, 1],
                    c=kmeansEtiketleri, cmap="viridis")
eksenler[0].set_title("K-Means (k=2): hilaller düz bir sınırla bölünür")
eksenler[1].scatter(olceklenmisVeri[~gurultuMu, 0], olceklenmisVeri[~gurultuMu, 1],
                    c=dbscanEtiketleri[~gurultuMu], cmap="viridis")
eksenler[1].scatter(olceklenmisVeri[gurultuMu, 0], olceklenmisVeri[gurultuMu, 1],
                    c="gray", marker="x", s=60, label="Gürültü (-1)")
eksenler[1].set_title("DBSCAN (eps=0.3, min_samples=5): hilaller ve gürültü")
eksenler[1].legend(loc="lower left")
plt.savefig("kmeans_vs_dbscan.png", dpi=200, bbox_inches="tight")