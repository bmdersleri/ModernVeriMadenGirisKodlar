# Doğru: learning_rate düşürülünce n_estimators üst sınırı yükseltilir;
# erken durdurmaya doğrulama kümesi karar verir, test kümesi en sona kalır
model = XGBClassifier(
    n_estimators=2000, learning_rate=0.03, max_depth=6,
    early_stopping_rounds=50, eval_metric="logloss", random_state=42,
)
model.fit(egitimX, egitimY, eval_set=[(dogrulamaX, dogrulamaY)], verbose=False)
print(f"En iyi ağaç sayısı: {model.best_iteration + 1}")
dogrulamaAuc = roc_auc_score(dogrulamaY, model.predict_proba(dogrulamaX)[:, 1])
testAuc = roc_auc_score(testY, model.predict_proba(testX)[:, 1])
print(f"Doğrulama AUC={dogrulamaAuc:.4f}, test AUC={testAuc:.4f}")
# Çıktı:
# En iyi ağaç sayısı: 477
# Doğrulama AUC=0.9677, test AUC=0.9775