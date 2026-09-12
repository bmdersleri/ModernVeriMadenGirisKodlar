# File: HataAyiklama.python
# Model örneklenir ve eğitim verisiyle eğitilir.
# Tek müşteri DataFrame biçiminde seçilir.
# Olasılık doğru sınıf indeksinden alınır.

import shap
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(egitim_ozellikleri, egitim_hedefi)

musteri = test_ozellikleri.iloc[[0]]
olasilik = model.predict_proba(musteri)[0, 1]

aciklayici = shap.TreeExplainer(model)
degerler = aciklayici.shap_values(musteri)

print(f"Olasılık: %{olasilik * 100:.1f}")

# Çıktı: Olasılık: %72.4