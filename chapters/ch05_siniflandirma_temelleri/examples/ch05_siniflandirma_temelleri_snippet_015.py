# Parça: kNN Mesafe Metriği ve k Seçimi kodunun değişkenlerini kullanır.
# Yanlış: öznitelikler farklı ölçeklerde, aylik_fatura mesafede ağır basar
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_egitim, y_egitim)  # X_egitim ölçeklenmemiş