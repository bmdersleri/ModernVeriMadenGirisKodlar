# Dosya: churn_debug_hatali.py (parça: kasıtlı olarak hatalı)
# Amaç: Bilerek hatalı dengesiz sınıflandırma deneyi.
# Kod, sızıntı ve yanlış metrik kullanımını içerir; sonucu güvenilir değildir.

from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

dengeli_ozellikler, dengeli_hedef = SMOTE().fit_resample(ozellikler, hedef)
egitim_x, test_x, egitim_y, test_y = train_test_split(
    dengeli_ozellikler, dengeli_hedef, test_size=0.3
)
model = LogisticRegression().fit(test_x, test_y)
print(model.score(test_x, test_y))