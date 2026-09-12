# File: ChurnModelDebug.python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

X, y = make_classification(n_samples=1500, n_features=10, weights=[0.8, 0.2])

# Hata: stratify eksik, dengesiz siniflar bolmede bozulabilir
egitimX, testX, egitimY, testY = train_test_split(X, y, test_size=0.2)

model = XGBClassifier(
    n_estimators=100,
    learning_rate=1.5,       # Hata: ogrenme orani gecerli araligin disinda
    max_depth=-3,             # Hata: negatif derinlik gecersiz
    num_leaves=50,             # Hata: bu parametre XGBoost'ta degil LightGBM'de var
)
model.fit(egitimX, egitimY)

dogruluk = model.score(testX, testY)
print("Dogruluk:" + dogruluk)   # Hata: string ile float dogrudan birlestirilemez

en_iyi_ozellik = model.feature_importance_
# Hata: yanlis oznitelik adi (alt cizgi eksik/yanlis)
print(en_iyi_ozellik)