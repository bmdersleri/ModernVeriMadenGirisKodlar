# File: ChurnDebug.python
# Amaç: Sızıntısız ve tekrar üretilebilir deney kurmak.
# SMOTE yalnızca eğitim verisinde uygulanır.
# Çıktı: PR-AUC, gerçekçi performansı özetler.

from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

egitim_x, test_x, egitim_y, test_y = train_test_split(
    ozellikler, hedef, test_size=0.3, stratify=hedef, random_state=42
)
dengeli_egitim_x, dengeli_egitim_y = SMOTE(random_state=42).fit_resample(
    egitim_x, egitim_y
)
model = LogisticRegression(max_iter=1000, random_state=42).fit(
    dengeli_egitim_x, dengeli_egitim_y
)
print(average_precision_score(test_y, model.predict_proba(test_x)[:, 1]))
# Beklenen Çıktı: Test kümesinde hesaplanmış gerçekçi bir PR-AUC değeri.