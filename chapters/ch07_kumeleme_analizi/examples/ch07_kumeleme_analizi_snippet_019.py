# Dogru: once standartlastir, sonra eps degerini k-distance grafigiyle sec
from sklearn.preprocessing import StandardScaler
olceklenmisVeri = StandardScaler().fit_transform(hamVeri)
dbscanModeli = DBSCAN(eps=0.3, min_samples=5)
dbscanModeli.fit(olceklenmisVeri)