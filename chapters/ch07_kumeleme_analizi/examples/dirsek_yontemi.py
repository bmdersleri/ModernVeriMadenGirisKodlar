# Dosya: 07_02_dirsek_yontemi.py
# Amaç: farklı k değerleri için inertia hesaplayıp dirsek noktasını görselleştirmek
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisVerisi = load_iris()
olcekleyici = StandardScaler()
olceklenmisVeri = olcekleyici.fit_transform(irisVerisi.data)

# k=1'den k=10'a kadar inertia değerlerini topla
inertiaListesi = []
kAraligi = range(1, 11)
for kDegeri in kAraligi:
    # Her k için ayrı bir KMeans modeli eğitiliyor
    geciciModel = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    geciciModel.fit(olceklenmisVeri)
    inertiaListesi.append(geciciModel.inertia_)

# Sonuçları sözlük olarak da tutalım (raporlama için, bir ondalığa yuvarlanmış)
inertiaSozlugu = {k: round(v, 1) for k, v in zip(kAraligi, inertiaListesi)}
print("k -> inertia değerleri:", inertiaSozlugu)
# Bir k'dan sonrakine geçerken inertia ne kadar düşüyor?
dususler = [round(inertiaListesi[i] - inertiaListesi[i + 1], 1) for i in range(9)]
print("Ardışık düşüşler (1→2, 2→3, ...):", dususler)
# Çıktı: k -> inertia değerleri: {1: 600.0, 2: 222.4, 3: 139.8, 4: 114.1,
# 5: 90.9, 6: 81.5, 7: 72.6, 8: 62.5, 9: 55.1, 10: 47.4}
# Çıktı: Ardışık düşüşler (1→2, 2→3, ...): [377.6, 82.5, 25.7, 23.2, 9.4,
# 8.9, 10.1, 7.4, 7.7]

# Dirsek grafiğini çiz
plt.plot(kAraligi, inertiaListesi, marker="o")
plt.xlabel("Küme sayısı (k)")
plt.ylabel("Inertia (küme içi kareler toplamı)")
plt.title("Dirsek yöntemi ile k seçimi")
plt.axvline(x=3, color="red", linestyle="--", label="Tahmini dirsek noktası")
plt.legend()
plt.savefig("dirsek_grafigi.png", dpi=200, bbox_inches="tight")