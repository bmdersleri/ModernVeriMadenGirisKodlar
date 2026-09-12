# Yanlis: karar agaci icin StandardScaler kullanmaya calismak (gereksiz,
# zarasiz ama kafa karistirici)
from sklearn.preprocessing import StandardScaler
olcekleyici = StandardScaler()
X_olcekli = olcekleyici.fit_transform(oznitelik_matrisi)
karar_agaci.fit(X_olcekli, churn_etiketi)
# Sonuc degismez ama gereksiz karmasiklik eklenir