# Doğru: dengesiz sınıfta AUC, F1 ve recall birlikte izlenir
from sklearn.metrics import roc_auc_score, f1_score, recall_score
from xgboost import XGBClassifier

xgbModel = XGBClassifier(n_estimators=200, max_depth=4, random_state=42)
for ad, m in [("Sabit model", model), ("XGBoost", xgbModel.fit(egitimX, egitimY))]:
    tahmin = m.predict(testX)
    olasilik = m.predict_proba(testX)[:, 1]
    print(f"{ad}: doğruluk={accuracy_score(testY, tahmin):.3f}, "
          f"AUC={roc_auc_score(testY, olasilik):.3f}, "
          f"F1={f1_score(testY, tahmin, zero_division=0):.3f}, "
          f"recall={recall_score(testY, tahmin):.3f}")
# Çıktı:
# Sabit model: doğruluk=0.748, AUC=0.500, F1=0.000, recall=0.000
# XGBoost: doğruluk=0.948, AUC=0.983, F1=0.894, recall=0.873