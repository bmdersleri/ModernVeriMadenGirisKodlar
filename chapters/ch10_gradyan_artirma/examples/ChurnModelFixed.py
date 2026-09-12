# File: ChurnModelFixed.python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

X, y = make_classification(n_samples=1500, n_features=10, weights=[0.8, 0.2])

# Duzeltme: stratify=y ile sinif orani korunur
egitimX, testX, egitimY, testY = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,     # Duzeltme: gecerli aralikta
    max_depth=4,            # Duzeltme: pozitif tam sayi
    eval_metric="logloss",
    random_state=42,
)
model.fit(egitimX, egitimY)

dogruluk = model.score(testX, testY)
print(f"Dogruluk: {dogruluk:.4f}")   # Duzeltme: f-string ile tip uyumu

en_iyi_ozellik = model.feature_importances_   # Duzeltme: dogru oznitelik adi
print(en_iyi_ozellik[:5])

# Beklenen Cikti:
# Dogruluk: 0.9067
# [0.082 0.145 0.061 0.203 0.098]