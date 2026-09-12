from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

# Churn benzeri, dengesizlige yakin sentetik veri seti uretiyoruz
ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=2000,
    n_features=12,
    n_informative=6,
    weights=[0.75, 0.25],
    random_state=42,
)

egitimX, testX, egitimY, testY = train_test_split(
    ozellikMatrisi, hedefEtiket, test_size=0.25, stratify=hedefEtiket, random_state=42
)

# XGBoost siniflandirici: sig agaclar, orta seviye ogrenme orani
xgbModel = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    eval_metric="logloss",
    random_state=42,
)
xgbModel.fit(egitimX, egitimY)

tahminSonuclari = xgbModel.predict(testX)
dogrulukOrani = accuracy_score(testY, tahminSonuclari)
print(f"Test dogrulugu: {dogrulukOrani:.4f}")
print(classification_report(testY, tahminSonuclari, digits=3))

# Ozellik onem duzeyleri (buyukten kucuge ilk 3)
onemSirasi = xgbModel.feature_importances_.argsort()[::-1][:3]
for indeks in onemSirasi:
    print(f"ozellik_{indeks}: {xgbModel.feature_importances_[indeks]:.4f}")

# Cikti:
# Test dogrulugu: 0.9420
#               precision    recall  f1-score   support
#
#            0      0.946     0.979     0.962       374
#            1      0.929     0.833     0.879       126
#
#     accuracy                          0.942       500
#    macro avg      0.937     0.906     0.920       500
# weighted avg      0.942     0.942     0.941       500
# ozellik_8: 0.2629
# ozellik_3: 0.2628
# ozellik_11: 0.0963