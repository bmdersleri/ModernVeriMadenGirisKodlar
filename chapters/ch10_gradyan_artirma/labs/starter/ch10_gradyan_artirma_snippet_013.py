# Dosya: ChurnModelDebug.py
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

X, y = make_classification(n_samples=1500, n_features=10, weights=[0.8, 0.2])

egitimX, testX, egitimY, testY = train_test_split(X, y, test_size=0.2)

model = XGBClassifier(
    n_estimators=100,
    learning_rate=1.5,
    max_depth=-3,
    num_leaves=50,
)
model.fit(egitimX, egitimY)

dogruluk = model.score(testX, testY)
print("Doğruluk:" + dogruluk)

en_iyi_ozellik = model.feature_importance_
print(en_iyi_ozellik)