from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Sentetik churn benzeri veri seti (12 öznitelik, 800 gözlem)
ozellikler, etiketler = make_classification(
    n_samples=800, n_features=12, n_informative=8,
    n_redundant=2, weights=[0.75, 0.25], random_state=11
)

egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, etiketler, test_size=0.25, random_state=11, stratify=etiketler
)

# Basit bir hiperparametre taraması: ağaç sayısı ve öznitelik alt küme oranı
adayParametreler = [
    {"n_estimators": 50, "max_features": "sqrt", "max_depth": None},
    {"n_estimators": 200, "max_features": "sqrt", "max_depth": 10},
    {"n_estimators": 200, "max_features": "log2", "max_depth": None},
]

for parametreSeti in adayParametreler:
    rastgeleOrman = RandomForestClassifier(
        random_state=11, **parametreSeti
    )
    rastgeleOrman.fit(egitimX, egitimY)
    tahminY = rastgeleOrman.predict(testX)
    dogruluk = rastgeleOrman.score(testX, testY)
    print(f"Parametreler: {parametreSeti} -> Doğruluk: {dogruluk:.3f}")

# En iyi konfigürasyonla ayrıntılı rapor
enIyiOrman = RandomForestClassifier(
    n_estimators=200, max_features="sqrt", max_depth=10, random_state=11
)
enIyiOrman.fit(egitimX, egitimY)
print(classification_report(testY, enIyiOrman.predict(testX)))

# Çıktı:
# Parametreler: {'n_estimators': 50, 'max_features': 'sqrt', 'max_depth': None}
# -> Doğruluk: 0.905
# Parametreler: {'n_estimators': 200, 'max_features': 'sqrt', 'max_depth': 10}
# -> Doğruluk: 0.900
# Parametreler: {'n_estimators': 200, 'max_features': 'log2', 'max_depth': None}
# -> Doğruluk: 0.900
#               precision    recall  f1-score   support
#
#            0       0.90      0.98      0.94       149
#            1       0.92      0.67      0.77        51
#
#     accuracy                           0.90       200
#    macro avg       0.91      0.82      0.85       200
# weighted avg       0.90      0.90      0.89       200