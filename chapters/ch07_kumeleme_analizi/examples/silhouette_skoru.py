# Dosya: 07_03_silhouette_skoru.py
# Amac: farkli k degerleri icin silhouette skoru hesaplayip dirsek
# sonucuyla karsilastirmak
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

irisVerisi = load_iris()
olceklenmisVeri = StandardScaler().fit_transform(irisVerisi.data)

# k=2'den k=8'e kadar silhouette skorlarini hesapla (k=1 icin tanimsizdir)
silhouetteSonuclari = {}
for kDegeri in range(2, 9):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    kumeEtiketleri = model.fit_predict(olceklenmisVeri)
    ortalamaSkor = silhouette_score(olceklenmisVeri, kumeEtiketleri)
    silhouetteSonuclari[kDegeri] = round(ortalamaSkor, 4)

print("k -> ortalama silhouette skoru:", silhouetteSonuclari)
# Cikti: k -> ortalama silhouette skoru: {2: 0.5818, 3: 0.4599, 4: 0.3869,
# 5: 0.3459, ...}

# En iyi k'yi otomatik sec
enIyiK = max(silhouetteSonuclari, key=silhouetteSonuclari.get)
print(f"Silhouette skoruna gore onerilen k: {enIyiK}")
# Cikti: Silhouette skoruna gore onerilen k: 2

# k=3 icin nokta bazli skorlari incele (dirsek yontemi k=3 onermisti)
modelK3 = KMeans(n_clusters=3, n_init=10, random_state=42)
etiketlerK3 = modelK3.fit_predict(olceklenmisVeri)
nokrtaBazliSkorlar = silhouette_samples(olceklenmisVeri, etiketlerK3)
print("k=3 icin minimum nokta skoru:", round(nokrtaBazliSkorlar.min(), 4))
# Cikti: k=3 icin minimum nokta skoru: -0.0249