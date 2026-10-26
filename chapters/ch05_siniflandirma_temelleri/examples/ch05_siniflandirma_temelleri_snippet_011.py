# Parça: Karar Ağacı Kurulumu kodunun değişkenlerini kullanır.
# Yanlış: hiçbir sınırlama yok, ağaç aşırı büyüyecek
model = DecisionTreeClassifier(random_state=42)
model.fit(X_egitim, y_egitim)