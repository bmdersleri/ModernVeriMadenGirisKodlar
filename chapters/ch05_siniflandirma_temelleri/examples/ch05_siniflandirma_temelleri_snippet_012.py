# Parça: Karar Ağacı Kurulumu kodunun değişkenlerini kullanır.
# Doğru: en azından bir pre-pruning parametresi belirlenmeli
model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=42)
model.fit(X_egitim, y_egitim)