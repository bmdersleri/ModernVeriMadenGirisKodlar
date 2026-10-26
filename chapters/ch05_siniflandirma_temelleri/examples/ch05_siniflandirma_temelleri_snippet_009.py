# Parça: Karar Ağacı Kurulumu kodunun değişkenlerini kullanır.
# Yanlış: karar ağacı için StandardScaler kullanmak (gereksiz, zararsız ama
# kafa karıştırıcı)
from sklearn.preprocessing import StandardScaler
olcekleyici = StandardScaler()
X_olcekli = olcekleyici.fit_transform(oznitelik_matrisi)
karar_agaci.fit(X_olcekli, churn_etiketi)
# Sonuç değişmez ama gereksiz karmaşıklık eklenir