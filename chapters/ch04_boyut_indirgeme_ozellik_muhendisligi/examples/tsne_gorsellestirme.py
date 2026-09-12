import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Sentetik veri: iki ayrı müşteri kümesi (churn eden / etmeyen) simüle ediliyor
rastgeleUretici = np.random.default_rng(11)
kume1 = rastgeleUretici.normal(loc=0, scale=1, size=(150, 10))
kume2 = rastgeleUretici.normal(loc=4, scale=1, size=(150, 10))
tumVeri = np.vstack([kume1, kume2])
etiketler = np.array([0] * 150 + [1] * 150)  # 0: churn etmeyen, 1: churn eden

# Ölçekleme, t-SNE ve PCA için ortak ön adım
olcekleyici = StandardScaler()
veriOlcekli = olcekleyici.fit_transform(tumVeri)

# 1) PCA ile 2 boyuta izdüşüm
pcaIzdusum = PCA(n_components=2, random_state=42).fit_transform(veriOlcekli)

# 2) t-SNE ile 2 boyuta izdüşüm - perplexity, komşuluk genişliğini kontrol eder
tsneIzdusum = TSNE(
    n_components=2, perplexity=30, random_state=42, init="pca"
).fit_transform(veriOlcekli)

# 3) Görsel karşılaştırma: yan yana iki alt grafik
sekil, eksenler = plt.subplots(1, 2, figsize=(12, 5))

eksenler[0].scatter(pcaIzdusum[:, 0], pcaIzdusum[:, 1], c=etiketler, cmap="coolwarm")
eksenler[0].set_title("PCA - 2 Boyutlu İzdüşüm")

eksenler[1].scatter(tsneIzdusum[:, 0], tsneIzdusum[:, 1], c=etiketler, cmap="coolwarm")
eksenler[1].set_title("t-SNE - 2 Boyutlu İzdüşüm (perplexity=30)")

plt.tight_layout()
plt.savefig("pca_tsne_karsilastirma.png")
# Çıktı: pca_tsne_karsilastirma.png dosyasına iki kümenin ayrımı kaydedildi