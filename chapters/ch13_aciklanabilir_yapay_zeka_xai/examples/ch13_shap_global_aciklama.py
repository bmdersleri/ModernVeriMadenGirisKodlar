# File: ch13_shap_global_aciklama.py
# SHAP, rastgele ormanın tüm test verisindeki davranışını inceler.
# Grafik, özelliklerin tahmine yönlü katkılarını gösterir.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ch13_kara_kutu_model import kara_kutu_modeli, test_ozellikleri

# shap.Explainer ağaç modelini tanır ve TreeExplainer seçer.
aciklayici = shap.Explainer(kara_kutu_modeli)
# Explanation nesnesi: (müşteri, özellik, sınıf); sınıf 1 = ayrılma.
aciklama = aciklayici(test_ozellikleri)[:, :, 1]
print(f"Açıklayıcı: {type(aciklayici).__name__}")

shap.plots.beeswarm(aciklama, show=False, color_bar_label="Özellik değeri")
renk_cubugu = plt.gcf().axes[-1]
renk_cubugu.set_yticklabels(["Düşük", "Yüksek"])
plt.title("Global SHAP özeti (100 test müşterisi)")
plt.xlabel("SHAP değeri (ayrılma olasılığına katkı)")
plt.tight_layout()
plt.savefig("ch13_shap_global_ozet.png", dpi=200)
plt.close()

ortalama_mutlak_katki = pd.DataFrame({
    "özellik": test_ozellikleri.columns,
    "ortalama_mutlak_shap": np.abs(aciklama.values).mean(axis=0)
}).sort_values("ortalama_mutlak_shap", ascending=False)
print(ortalama_mutlak_katki.round(3).to_string(index=False))

# Özet grafiğinin okunuşu: değer ile katkı arasındaki ilişkinin yönü
for sira, ozellik_adi in enumerate(test_ozellikleri.columns):
    r = np.corrcoef(test_ozellikleri[ozellik_adi], aciklama.values[:, sira])[0, 1]
    print(f"{ozellik_adi}: değer–SHAP korelasyonu {r:+.2f}")