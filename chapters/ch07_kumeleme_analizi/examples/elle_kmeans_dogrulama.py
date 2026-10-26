# Dosya: 07_11_elle_kmeans_dogrulama.py
# Amaç: altı noktalı elle K-Means turunu scikit-learn ile doğrulamak
import numpy as np
from sklearn.cluster import KMeans

noktalar = np.array([[1, 1], [2, 1], [1, 2], [5, 4], [6, 5], [5, 6]], dtype=float)
baslangic = np.array([[1, 1], [2, 1]], dtype=float)  # P1 ve P2 başlangıç merkezi

model = KMeans(n_clusters=2, init=baslangic, n_init=1).fit(noktalar)
print("Etiketler:", model.labels_.tolist())
print("Merkezler:", model.cluster_centers_.round(3).tolist())
print(f"Inertia: {model.inertia_:.3f}, tur sayısı: {model.n_iter_}")