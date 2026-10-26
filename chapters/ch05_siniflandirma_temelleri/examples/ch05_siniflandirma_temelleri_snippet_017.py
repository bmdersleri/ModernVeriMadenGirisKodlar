# Parça: kNN Mesafe Metriği ve k Seçimi kodunun değişkenlerini kullanır.
# Yanlış: test verisine de fit_transform uygulamak veri sızıntısına (data
# leakage) yol açar
X_test_olcekli = olcekleyici.fit_transform(X_test)