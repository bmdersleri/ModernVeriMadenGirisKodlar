# Dosya: EnsembleDebug.py
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

ozellikler, etiketler = make_classification(n_samples=400, n_features=8, random_state=5)

egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, etiketler, test_size=1.5, random_state=5
)

# Model kuruluyor ama bootstrap kapatılmış
ormanModeli = RandomForestClassifier(
    n_estimators=100,
    bootstrap=False,
    oob_score=True,
    max_features="square",
    random_state=5
)

# Öznitelik önemine fit() çağrılmadan erişilmeye çalışılıyor
print(ormanModeli.feature_importances_)

ormanModeli.fit(egitimX, egitimY)

dogruluk = ormanModel.score(testX, testY)
print(f"Doğruluk: {dogruluk}")
