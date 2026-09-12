# precision_recall_hesaplama.py
# Churn modelinde kesinlik ve duyarlılığı hesaplama, iş maliyeti bağlamında yorumlama

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, classification_report

# Dengesiz churn benzeri veri
churnOzellikler, churnEtiketler = make_classification(
    n_samples=2500, n_features=8, weights=[0.85, 0.15], random_state=15
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
    random_state=15
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xEgitim, yEgitim)
tahminEtiketleri = model.predict(xTest)

# Kesinlik: pozitif tahminlerin ne kadarı doğru?
kesinlikDegeri = precision_score(yTest, tahminEtiketleri)
# Duyarlılık: gerçek churn'lerin ne kadarı yakalandı?
duyarlilikDegeri = recall_score(yTest, tahminEtiketleri)

print(f"Kesinlik (precision): {kesinlikDegeri:.3f}")
print(f"Duyarlılık (recall): {duyarlilikDegeri:.3f}")
print(
    classification_report(
        yTest, tahminEtiketleri, target_names=["churn-etmeyen", "churn-eden"]
    )
)
# Çıktı:
# Kesinlik (precision): 0.683
# Duyarlılık (recall): 0.896
#                precision    recall  f1-score   support
#
# churn-etmeyen       0.98      0.92      0.95       529
#    churn-eden       0.68      0.90      0.77        96
#
#      accuracy                           0.92       625
#     macro avg       0.83      0.91      0.86       625
#  weighted avg       0.93      0.92      0.92       625