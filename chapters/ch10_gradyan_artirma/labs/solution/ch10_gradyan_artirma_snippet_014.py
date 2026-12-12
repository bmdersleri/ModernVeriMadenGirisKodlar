# Dosya: ChurnModelFixed.py
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Düzeltme: random_state ile veri ve bölme her çalıştırmada aynı
X, y = make_classification(
    n_samples=1500, n_features=10, weights=[0.8, 0.2], random_state=42
)

# Düzeltme: stratify=y ile sınıf oranı korunur
egitimX, testX, egitimY, testY = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,     # Düzeltme: 0-1 aralığında, küçük adım
    max_depth=4,           # Düzeltme: pozitif tam sayı
    eval_metric="logloss",
    random_state=42,
)                          # Düzeltme: num_leaves kaldırıldı (LightGBM'e özgü)
model.fit(egitimX, egitimY)

dogruluk = model.score(testX, testY)
print(f"Doğruluk: {dogruluk:.4f}")   # Düzeltme: f-string ile tip uyumu

en_iyi_ozellik = model.feature_importances_   # Düzeltme: doğru öznitelik adı
print(np.round(en_iyi_ozellik[:5], 3))
# Çıktı:
# Doğruluk: 0.9233
# [0.023 0.087 0.026 0.145 0.025]