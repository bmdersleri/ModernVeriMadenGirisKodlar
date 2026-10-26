# Dosya: 07_03_silhouette_skoru.py
# Amaç: farklı k değerleri için silhouette skoru hesaplayıp dirsek
# sonucuyla karşılaştırmak
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisVerisi = load_iris()
olceklenmisVeri = StandardScaler().fit_transform(irisVerisi.data)

# k=2'den k=8'e kadar silhouette skorlarını hesapla (k=1 için tanımsızdır)
silhouetteSonuclari = {}
for kDegeri in range(2, 9):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    kumeEtiketleri = model.fit_predict(olceklenmisVeri)
    ortalamaSkor = silhouette_score(olceklenmisVeri, kumeEtiketleri)
    silhouetteSonuclari[kDegeri] = round(float(ortalamaSkor), 4)

print("k -> ortalama silhouette skoru:", silhouetteSonuclari)

# En iyi k'yı otomatik seç
enIyiK = max(silhouetteSonuclari, key=silhouetteSonuclari.get)
print(f"Silhouette skoruna göre önerilen k: {enIyiK}")

# k=3 için nokta bazlı skorları incele (dirsek yöntemi k=3 önermişti)
modelK3 = KMeans(n_clusters=3, n_init=10, random_state=42)
etiketlerK3 = modelK3.fit_predict(olceklenmisVeri)
noktaBazliSkorlar = silhouette_samples(olceklenmisVeri, etiketlerK3)
print("k=3 için minimum nokta skoru:", round(float(noktaBazliSkorlar.min()), 4))
print("k=3 için negatif skorlu nokta sayısı:", int((noktaBazliSkorlar < 0).sum()))
# Çıktı: k -> ortalama silhouette skoru: {2: 0.5818, 3: 0.4599, 4: 0.3869,
# 5: 0.3459, 6: 0.3171, 7: 0.3202, 8: 0.3387}
# Çıktı: Silhouette skoruna göre önerilen k: 2
# Çıktı: k=3 için minimum nokta skoru: -0.0249
# Çıktı: k=3 için negatif skorlu nokta sayısı: 2

# Silhouette eğrisini çiz
plt.plot(list(silhouetteSonuclari), list(silhouetteSonuclari.values()), marker="o")
plt.xlabel("Küme sayısı (k)")
plt.ylabel("Ortalama silhouette skoru")
plt.title("k'ya göre ortalama silhouette skoru")
plt.savefig("silhouette_grafigi.png", dpi=200, bbox_inches="tight")