# Parça: kNN Mesafe Metriği ve k Seçimi kodunun değişkenlerini kullanır.
# Doğru: önce StandardScaler ile ölçekleme yapılır, sonra eğitim yapılır
olcekleyici = StandardScaler()
X_egitim_olcekli = olcekleyici.fit_transform(X_egitim)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_egitim_olcekli, y_egitim)