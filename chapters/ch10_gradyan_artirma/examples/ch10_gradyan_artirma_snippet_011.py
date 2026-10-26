from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# bolum10_kod02'deki dengesiz veri (%75 / %25)
ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=2000, n_features=12, n_informative=6,
    weights=[0.75, 0.25], random_state=42,
)
egitimX, testX, egitimY, testY = train_test_split(
    ozellikMatrisi, hedefEtiket, test_size=0.25, stratify=hedefEtiket, random_state=42
)

# Yanlış: herkese "ayrılmayacak" diyen model, yalnızca doğrulukla ölçülüyor
model = DummyClassifier(strategy="most_frequent").fit(egitimX, egitimY)
dogruluk = accuracy_score(testY, model.predict(testX))
print(f"Doğruluk: {dogruluk:.3f}")
# Çıktı:
# Doğruluk: 0.748