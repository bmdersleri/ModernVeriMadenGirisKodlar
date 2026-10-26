# Dosya: 07_01_kmeans_temel.py
# Amaç: Iris veri kümesi üzerinde K-Means kümeleme algoritmasının temel kullanımı
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Iris veri kümesini yükle (görselleştirme için yalnızca iki özellik seçildi)
irisVerisi = load_iris()
ozellikMatrisi = irisVerisi.data[:, [0, 2]]  # sepal length, petal length

# Özellikleri standartlaştır: K-Means uzaklık temelli olduğu için ölçek önemlidir
olcekleyici = StandardScaler()
olceklenmisVeri = olcekleyici.fit_transform(ozellikMatrisi)

# K-Means modelini k=3 ile eğit (Iris'te bilinen 3 tür olduğu için seçildi)
kmeansModeli = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
kumeEtiketleri = kmeansModeli.fit_predict(olceklenmisVeri)

# Merkez noktalarını ve etiket dağılımını yazdır
print("Merkez noktaları (standartlaştırılmış uzayda):")
print(kmeansModeli.cluster_centers_)
kumeBoylari = {
    int(k): int((kumeEtiketleri == k).sum()) for k in sorted(set(kumeEtiketleri))
}
print("Küme başına nokta sayısı:", kumeBoylari)
print(f"Inertia: {kmeansModeli.inertia_:.2f}")
# Çıktı: Merkez noktaları (standartlaştırılmış uzayda):
# [[ 1.22961906  1.02844019]
#  [-1.01511749 -1.22865676]
#  [ 0.03665519  0.41744409]]
# Çıktı: Küme başına nokta sayısı: {0: 43, 1: 54, 2: 53}
# Çıktı: Inertia: 43.03

# Sonucu görselleştir
plt.scatter(
    olceklenmisVeri[:, 0], olceklenmisVeri[:, 1], c=kumeEtiketleri, cmap="viridis"
)
plt.scatter(kmeansModeli.cluster_centers_[:, 0], kmeansModeli.cluster_centers_[:, 1],
            c="red", marker="X", s=200, label="Merkezler")
plt.xlabel("Sepal length (standartlaştırılmış)")
plt.ylabel("Petal length (standartlaştırılmış)")
plt.legend()
plt.title("K-Means kümeleme sonucu (k=3)")
plt.savefig("kmeans_sonuc.png", dpi=200, bbox_inches="tight")