# Parça: hamVeri, ölçeklenmemiş sayısal sütunlardan oluşan bir tablodur.
# Doğru: standartlaştırma sonrası dirsek analizi
from sklearn.preprocessing import StandardScaler
olceklenmisVeri = StandardScaler().fit_transform(hamVeri)
for kDegeri in range(1, 11):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    model.fit(olceklenmisVeri)