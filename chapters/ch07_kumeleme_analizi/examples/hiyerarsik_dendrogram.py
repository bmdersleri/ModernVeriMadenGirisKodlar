# Dosya: 07_04_hiyerarsik_dendrogram.py
# Amac: hiyerarsik kumeleme sonucunu dendrogram olarak cizmek ve kesim esigi belirlemek
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisVerisi = load_iris()
olceklenmisVeri = StandardScaler().fit_transform(irisVerisi.data)

# Ward baglanti yontemiyle hiyerarsik birlesme matrisini hesapla
birlesmeMatrisi = linkage(olceklenmisVeri, method="ward")

# Dendrogrami ciz
plt.figure(figsize=(10, 5))
dendrogram(birlesmeMatrisi, truncate_mode="lastp", p=15)
plt.axhline(y=9, color="red", linestyle="--", label="Kesim esigi")
plt.xlabel("Ornek Kumeleri")
plt.ylabel("Birlesme Uzakligi")
plt.title("Hiyerarsik Kumeleme Dendrogrami")
plt.legend()
plt.savefig("dendrogram.png")

# Belirlenen esikten kesip kume etiketlerini al
# Not: son birlesme uzakliklari yaklasik ...4.24, 6.61, 8.00, 12.64, 27.25...
# seklindedir; 8.00 ile 12.64 arasindaki genis bosluk dogal 3-kumeli kesim
# noktasina karsilik gelir, bu yuzden esik t=9 olarak secildi
kumeEtiketleriHiyerarsik = fcluster(birlesmeMatrisi, t=9, criterion="distance")
print("Kesim sonrasi olusan kume sayisi:", len(set(kumeEtiketleriHiyerarsik)))
# Cikti: Kesim sonrasi olusan kume sayisi: 3

# Alternatif olarak dogrudan AgglomerativeClustering ile ayni sonucu elde et
aggModel = AgglomerativeClustering(n_clusters=3, linkage="ward")
aggEtiketler = aggModel.fit_predict(olceklenmisVeri)
print("AgglomerativeClustering ile kume dagilimi:",
      {k: list(aggEtiketler).count(k) for k in set(aggEtiketler)})
# Cikti: AgglomerativeClustering ile kume dagilimi: {np.int64(0): 71,
# np.int64(1): 49, np.int64(2): 30}