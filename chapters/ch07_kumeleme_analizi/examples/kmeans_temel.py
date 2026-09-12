# Dosya: 07_01_kmeans_temel.py
# Amac: Iris veri kumesi uzerinde K-Means kumeleme algoritmasinin temel kullanimi
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Iris veri kumesini yukle (sadece iki ozellik gorsellestirme icin secildi)
irisVerisi = load_iris()
ozellikMatrisi = irisVerisi.data[:, [0, 2]]  # sepal length, petal length

# Ozellikleri standartlastir: K-Means uzaklik temelli oldugu icin olcek onemlidir
olcekleyici = StandardScaler()
olceklenmisVeri = olcekleyici.fit_transform(ozellikMatrisi)

# K-Means modelini k=3 ile egit (Iris'te bilinen 3 tur oldugu icin secildi)
kmeansModeli = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
kumeEtiketleri = kmeansModeli.fit_predict(olceklenmisVeri)

# Merkez noktalarini ve etiket dagilimini yazdir
print("Merkez noktalari (standartlastirilmis uzayda):")
print(kmeansModeli.cluster_centers_)
print(
    "Kume basina nokta sayisi:",
    {k: list(kumeEtiketleri).count(k) for k in set(kumeEtiketleri)},
)
# Cikti: Merkez noktalari (standartlastirilmis uzayda):
# [[ 1.22961906  1.02844019]
#  [-1.01511749 -1.22865676]
#  [ 0.03665519  0.41744409]]
# Cikti: Kume basina nokta sayisi: {np.int32(0): 43, np.int32(1): 54, np.int32(2): 53}

# Sonucu gorsellestir
plt.scatter(
    olceklenmisVeri[:, 0], olceklenmisVeri[:, 1], c=kumeEtiketleri, cmap="viridis"
)
plt.scatter(kmeansModeli.cluster_centers_[:, 0], kmeansModeli.cluster_centers_[:, 1],
            c="red", marker="X", s=200, label="Merkezler")
plt.xlabel("Sepal Length (standartlastirilmis)")
plt.ylabel("Petal Length (standartlastirilmis)")
plt.legend()
plt.title("K-Means Kumeleme Sonucu (k=3)")
plt.savefig("kmeans_sonuc.png")