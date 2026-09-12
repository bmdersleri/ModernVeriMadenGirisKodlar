# Dosya: 07_02_dirsek_yontemi.py
# Amac: farkli k degerleri icin inertia hesaplayip dirsek noktasini gorsellestirmek
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisVerisi = load_iris()
olcekleyici = StandardScaler()
olceklenmisVeri = olcekleyici.fit_transform(irisVerisi.data)

# k=1'den k=10'a kadar inertia degerlerini topla
inertiaListesi = []
kAraligi = range(1, 11)
for kDegeri in kAraligi:
    # Her k icin ayri bir KMeans modeli egitiliyor
    gecikiModel = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    gecikiModel.fit(olceklenmisVeri)
    inertiaListesi.append(gecikiModel.inertia_)

# Sonuclari sozluk olarak da tutalim (raporlama icin)
inertiaSozlugu = dict(zip(kAraligi, inertiaListesi))
print("k -> inertia degerleri:", inertiaSozlugu)
# Cikti: k -> inertia degerleri: {1: 600.0, 2: 222.4, 3: 139.8, 4: 114.1, 5: 90.9, ...}

# Dirsek grafigini ciz
plt.plot(kAraligi, inertiaListesi, marker="o")
plt.xlabel("Kume Sayisi (k)")
plt.ylabel("Inertia (Kume Ici Kareler Toplami)")
plt.title("Dirsek Yontemi ile Optimum k Tespiti")
plt.axvline(x=3, color="red", linestyle="--", label="Tahmini dirsek noktasi")
plt.legend()
plt.savefig("dirsek_grafigi.png")