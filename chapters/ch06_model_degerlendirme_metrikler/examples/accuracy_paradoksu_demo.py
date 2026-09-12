# accuracy_paradoksu_demo.py
# Saf sınıflandırıcı ile gerçek modelin accuracy'sini karşılaştırma

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

# Ağır dengesiz churn benzeri veri (%8 churn oranı)
churnOzellikler, churnEtiketler = make_classification(
    n_samples=3000, n_features=6, weights=[0.92, 0.08], random_state=7
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.3, stratify=churnEtiketler,
    random_state=7
)

# Saf model: her zaman en sık sınıfı ("churn etmeyecek") tahmin eder
safModel = DummyClassifier(strategy="most_frequent")
safModel.fit(xEgitim, yEgitim)
safTahmin = safModel.predict(xTest)

# Gerçek model: lojistik regresyon
gercekModel = LogisticRegression(max_iter=500)
gercekModel.fit(xEgitim, yEgitim)
gercekTahmin = gercekModel.predict(xTest)

print(f"Saf model accuracy: {accuracy_score(yTest, safTahmin):.3f}")
print(f"Saf model recall (churn sınıfı): {recall_score(yTest, safTahmin):.3f}")
print(f"Gerçek model accuracy: {accuracy_score(yTest, gercekTahmin):.3f}")
print(f"Gerçek model recall (churn sınıfı): {recall_score(yTest, gercekTahmin):.3f}")
# Çıktı:
# Saf model accuracy: 0.916
# Saf model recall (churn sınıfı): 0.000
# Gerçek model accuracy: 0.939
# Gerçek model recall (churn sınıfı): 0.395