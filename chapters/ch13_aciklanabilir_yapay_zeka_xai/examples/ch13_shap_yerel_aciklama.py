# File: ch13_shap_yerel_aciklama.py
# Tek bir müşterinin ayrılma tahmini SHAP katkılarıyla açıklanmaktadır.
# Pozitif değerler ayrılma olasılığını artıran katkıları temsil eder.

import pandas as pd
import shap

from ch13_kara_kutu_model import kara_kutu_modeli, test_ozellikleri

aciklayici = shap.Explainer(kara_kutu_modeli)
aciklama = aciklayici(test_ozellikleri)[:, :, 1]

musteri_aciklamasi = aciklama[0]  # test kümesinin ilk müşterisi (satır 301)
secili_olasilik = kara_kutu_modeli.predict_proba(test_ozellikleri.iloc[[0]])[0, 1]

katki_tablosu = pd.DataFrame({
    "özellik": test_ozellikleri.columns,
    "değer": musteri_aciklamasi.data,
    "shap_katkısı": musteri_aciklamasi.values
}).sort_values("shap_katkısı", ascending=False)

temel_deger = musteri_aciklamasi.base_values
katki_toplami = musteri_aciklamasi.values.sum()
print(f"Ayrılma olasılığı: {secili_olasilik:.4f}")
print(katki_tablosu.to_string(index=False))
print(f"Temel değer + katkılar: {temel_deger:.4f} + {katki_toplami:.4f}"
      f" = {temel_deger + katki_toplami:.4f}")

kuvvet_grafigi = shap.plots.force(musteri_aciklamasi)
shap.save_html("ch13_shap_kuvvet_grafigi.html", kuvvet_grafigi)