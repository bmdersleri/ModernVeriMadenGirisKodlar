# Parça: hamVeri, ölçeklenmemiş sayısal sütunlardan oluşan bir tablodur.
# Doğru: önce standartlaştır, sonra eps değerini k-uzaklık grafiğiyle seç
from sklearn.preprocessing import StandardScaler
olceklenmisVeri = StandardScaler().fit_transform(hamVeri)
dbscanModeli = DBSCAN(eps=0.3, min_samples=5)
dbscanModeli.fit(olceklenmisVeri)