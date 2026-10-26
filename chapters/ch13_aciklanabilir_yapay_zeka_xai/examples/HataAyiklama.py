# File: HataAyiklama.py
# Bu kod, yerel açıklama hazırlarken çeşitli mantık ve tür hataları içerir.

import shap
from sklearn.ensemble import RandomForestClassifier

from ch13_kara_kutu_model import egitim_hedefi, egitim_ozellikleri, test_ozellikleri

model = RandomForestClassifier
model.fit(egitim_ozellikleri, egitim_hedefi)

musteri = test_ozellikleri.iloc[0]
olasilik = model.predict_proba(musteri)[1]

aciklayici = shap.TreeExplainer(model)
degerler = aciklayici.shap_values(musteri)
print(f"Olasılık: {tahmin_olasiligi}")
# Çıktı: AttributeError: 'DataFrame' object has no attribute '_validate_params'