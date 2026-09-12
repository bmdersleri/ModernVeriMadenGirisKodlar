# Dogru: dengesiz sinifta AUC / F1 / recall gibi metrikler birlikte izlenir
from sklearn.metrics import roc_auc_score, f1_score, recall_score
olasilik = model.predict_proba(testX)[:, 1]
print(f"AUC: {roc_auc_score(testY, olasilik):.3f}")
print(f"F1 (azinlik sinifi): {f1_score(testY, model.predict(testX)):.3f}")
print(f"Recall (azinlik sinifi): {recall_score(testY, model.predict(testX)):.3f}")