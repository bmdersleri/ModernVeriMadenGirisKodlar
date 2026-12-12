# Parça: kNN Mesafe Metriği ve k Seçimi kodunun değişkenlerini kullanır.
# Yanlış: test verisine de fit_transform uygulamak, eğitimden farklı bir
# ölçek öğrenir (eğitim–test tutarsızlığı)
X_test_olcekli = olcekleyici.fit_transform(X_test)
