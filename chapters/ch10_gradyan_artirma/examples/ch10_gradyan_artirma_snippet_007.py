# Yanlis: yuksek learning_rate + degismeyen agac sayisi -> asiri ogrenme
model = XGBClassifier(n_estimators=500, learning_rate=0.5, max_depth=6)
model.fit(egitimX, egitimY)
# Egitim AUC ~0.999, dogrulama AUC ~0.87 -> buyuk fark = overfitting isareti