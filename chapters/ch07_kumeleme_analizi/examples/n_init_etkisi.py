# Dosya: 07_08_n_init_etkisi.py
# Amaç: kötü bir başlangıcın K-Means'i yerel optimumda bıraktığını ve
# n_init ile birden fazla başlangıç denemenin bunu nasıl çözdüğünü göstermek
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# İlk örnekteki veri: iki özellik (sepal length, petal length), ölçeklenmiş
olceklenmisVeri = StandardScaler().fit_transform(load_iris().data[:, [0, 2]])

# Kötü başlangıç: üç merkezin üçü de alttaki küçük çiçek grubundan seçildi
kotuMerkezler = olceklenmisVeri[[4, 27, 29]]
kotuModel = KMeans(n_clusters=3, init=kotuMerkezler, n_init=1).fit(olceklenmisVeri)
print(f"Kötü başlangıç: inertia = {kotuModel.inertia_:.1f}, "
      f"küme boyları = {sorted(int((kotuModel.labels_ == k).sum()) for k in range(3))}")

# n_init=10: on farklı k-means++ başlangıcı denenir, en düşük inertia seçilir
iyiModel = KMeans(n_clusters=3, n_init=10, random_state=42).fit(olceklenmisVeri)
print(f"n_init=10: inertia = {iyiModel.inertia_:.1f}, "
      f"küme boyları = {sorted(int((iyiModel.labels_ == k).sum()) for k in range(3))}")

# Kurulu sürümün varsayılan n_init değeri
print("Varsayılan n_init:", KMeans().n_init)