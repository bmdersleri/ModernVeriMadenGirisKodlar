# File: ch13_lime_tahmin_aciklama.py
# LIME tek müşterinin tahmini etrafında yerel bir vekil model kurar.
# Açıklama hem HTML hem de PNG biçiminde kaydedilir.

import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

from ch13_kara_kutu_model import (
    ayrilma_olasiliklari, egitim_ozellikleri, kara_kutu_modeli,
    test_ozellikleri
)

secili_musteri = test_ozellikleri.iloc[[0]]  # satır 301

lime_aciklayici = LimeTabularExplainer(
    training_data=egitim_ozellikleri.values,
    feature_names=egitim_ozellikleri.columns.tolist(),
    class_names=["Ayrılmayacak", "Ayrılacak"],
    mode="classification",
    random_state=42
)

lime_aciklamasi = lime_aciklayici.explain_instance(
    data_row=secili_musteri.iloc[0].values,
    predict_fn=ayrilma_olasiliklari,
    num_features=3
)

lime_aciklamasi.save_to_file("ch13_lime_aciklama.html")

lime_figur = lime_aciklamasi.as_pyplot_figure()
lime_figur.set_size_inches(8, 4)
plt.title("LIME: müşteri 301 için yerel açıklama")
plt.xlabel("Vekil model katsayısı (ayrılma sınıfı)")
plt.tight_layout()
plt.savefig("ch13_lime_aciklama.png", dpi=200)
plt.close()

for kural, agirlik in lime_aciklamasi.as_list():
    print(f"{kural}: {agirlik:.3f}")

model_olasiligi = kara_kutu_modeli.predict_proba(secili_musteri)[0, 1]
print(f"Kesişim: {lime_aciklamasi.intercept[1]:.3f}")
print(f"Vekilin tahmini: {lime_aciklamasi.local_pred[0]:.3f}"
      f" (model: {model_olasiligi:.3f})")
print(f"Yerel uyum (ağırlıklı R²): {lime_aciklamasi.score:.3f}")