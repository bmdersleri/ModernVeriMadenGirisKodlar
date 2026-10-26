from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

# bolum10_kod04'teki veri; bu kez üçe bölünür: eğitim, doğrulama, test
ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=3000, n_features=15, n_informative=8, random_state=42
)
egitimX, kalanX, egitimY, kalanY = train_test_split(
    ozellikMatrisi, hedefEtiket, test_size=0.4, random_state=42
)
dogrulamaX, testX, dogrulamaY, testY = train_test_split(
    kalanX, kalanY, test_size=0.5, random_state=42
)

# Yanlış: yüksek learning_rate + değişmeyen ağaç sayısı -> aşırı öğrenme
model = XGBClassifier(
    n_estimators=500, learning_rate=0.5, max_depth=6, random_state=42
)
model.fit(egitimX, egitimY)
egitimAuc = roc_auc_score(egitimY, model.predict_proba(egitimX)[:, 1])
dogrulamaAuc = roc_auc_score(dogrulamaY, model.predict_proba(dogrulamaX)[:, 1])
print(f"Eğitim AUC={egitimAuc:.4f}, doğrulama AUC={dogrulamaAuc:.4f}")
# Çıktı:
# Eğitim AUC=1.0000, doğrulama AUC=0.9619