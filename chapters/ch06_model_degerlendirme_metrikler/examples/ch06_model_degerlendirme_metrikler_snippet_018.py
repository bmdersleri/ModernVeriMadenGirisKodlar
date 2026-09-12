# Doğru: eğri çizimi için sürekli olasılık skorları gerekir
fprDegerleri, tprDegerleri, _ = roc_curve(yTest, model.predict_proba(xTest)[:, 1])