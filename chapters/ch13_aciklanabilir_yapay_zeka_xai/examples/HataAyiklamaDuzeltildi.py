# File: HataAyiklamaDuzeltildi.py
# Model örneklenir ve eğitim verisiyle eğitilir.
# Tek müşteri DataFrame biçiminde seçilir; olasılık doğru eksenden alınır.

import shap
from sklearn.ensemble import RandomForestClassifier

from ch13_kara_kutu_model import egitim_hedefi, egitim_ozellikleri, test_ozellikleri

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(egitim_ozellikleri, egitim_hedefi)

musteri = test_ozellikleri.iloc[[0]]
olasilik = model.predict_proba(musteri)[0, 1]

aciklama = shap.Explainer(model)(musteri)[0, :, 1]

print(f"Olasılık: %{olasilik * 100:.1f}")
print(f"SHAP katkıları: {aciklama.values.round(3)}")
# Çıktı: Olasılık: %96.0
# Çıktı: SHAP katkıları: [0.563 0.107 0.042]