# Dogru: once standartlastir, sonra kumele
from sklearn.preprocessing import StandardScaler
olcekleyici = StandardScaler()
olceklenmisVeri = olcekleyici.fit_transform(hamVeri)
kumeleme = KMeans(n_clusters=3, n_init=10, random_state=42)
kumeleme.fit(olceklenmisVeri)