# Parça: hamVeri, aylık ücret ve hizmet sayısı sütunlu bir tablodur.
# Doğru: önce standartlaştır, sonra kümele
from sklearn.preprocessing import StandardScaler
olcekleyici = StandardScaler()
olceklenmisVeri = olcekleyici.fit_transform(hamVeri)
kumeleme = KMeans(n_clusters=3, n_init=10, random_state=42)
kumeleme.fit(olceklenmisVeri)