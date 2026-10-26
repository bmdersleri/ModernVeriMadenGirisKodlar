# Dosya: 07_04_hiyerarsik_dendrogram.py
# Amaç: hiyerarşik kümeleme sonucunu dendrogram olarak çizmek ve kesim eşiği belirlemek
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisVerisi = load_iris()
olceklenmisVeri = StandardScaler().fit_transform(irisVerisi.data)

# Ward bağlantı yöntemiyle hiyerarşik birleşme matrisini hesapla
birlesmeMatrisi = linkage(olceklenmisVeri, method="ward")

# Son beş birleşmenin uzaklıkları: aralarındaki en geniş boşluk kesim yeridir
print("Son beş birleşme uzaklığı:", birlesmeMatrisi[-5:, 2].round(2).tolist())

# Dendrogramı çiz
plt.figure(figsize=(10, 5))
dendrogram(birlesmeMatrisi, truncate_mode="lastp", p=15)
plt.axhline(y=9, color="red", linestyle="--", label="Kesim eşiği")
plt.xlabel("Örnek kümeleri")
plt.ylabel("Birleşme uzaklığı")
plt.title("Hiyerarşik kümeleme dendrogramı")
plt.legend()
plt.savefig("dendrogram.png", dpi=200, bbox_inches="tight")

# 8.00 ile 12.64 arasındaki boşluğa düşen t=9 eşiğinden kes
kumeEtiketleriHiyerarsik = fcluster(birlesmeMatrisi, t=9, criterion="distance")
print("Kesim sonrası oluşan küme sayısı:", len(set(kumeEtiketleriHiyerarsik)))
print("fcluster küme boyları:",
      sorted(int((kumeEtiketleriHiyerarsik == k).sum())
             for k in set(kumeEtiketleriHiyerarsik)))

# Alternatif olarak doğrudan AgglomerativeClustering ile aynı sonucu elde et
aggModel = AgglomerativeClustering(n_clusters=3, linkage="ward")
aggEtiketler = aggModel.fit_predict(olceklenmisVeri)
print("AgglomerativeClustering ile küme dağılımı:",
      {int(k): int((aggEtiketler == k).sum()) for k in sorted(set(aggEtiketler))})
# Çıktı: Son beş birleşme uzaklığı: [4.24, 6.61, 8.0, 12.64, 27.25]
# Çıktı: Kesim sonrası oluşan küme sayısı: 3
# Çıktı: fcluster küme boyları: [30, 49, 71]
# Çıktı: AgglomerativeClustering ile küme dağılımı: {0: 71, 1: 49, 2: 30}