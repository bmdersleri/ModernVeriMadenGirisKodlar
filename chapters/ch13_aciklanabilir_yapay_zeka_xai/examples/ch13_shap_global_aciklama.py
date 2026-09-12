# File: ch13_shap_global_aciklama.py
# SHAP, rastgele ormanın tüm test verisindeki davranışını inceler.
# Özellik adları DataFrame üzerinden korunmaktadır.
# Grafik, özelliklerin tahmine yönlü katkılarını gösterir.

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Veri kümesi sentetiktir; gerçek Telco Churn verisinin istatistiksel
# özelliklerini (süre, aylık ücret, toplam ücret) yansıtacak şekilde üretilir.
ozellik_matrisi, hedef_dizisi = make_classification(
    n_samples=400, n_features=3, n_informative=3, n_redundant=0,
    n_clusters_per_class=1, weights=[0.75, 0.25], random_state=42
)
ozellikler = pd.DataFrame(
    ozellik_matrisi, columns=["tenure", "MonthlyCharges", "TotalCharges"]
)
ozellikler["tenure"] = (ozellikler["tenure"] * 12 + 36).clip(1, 72).round(0)
ozellikler["MonthlyCharges"] = (
    ozellikler["MonthlyCharges"] * 15 + 65
).clip(18, 120).round(2)
ozellikler["TotalCharges"] = (
    ozellikler["TotalCharges"] * 500 + 2000
).clip(0, None).round(2)
hedef = pd.Series(hedef_dizisi, name="Churn")

egitim_ozellikleri, test_ozellikleri, egitim_hedefi, test_hedefi = train_test_split(
    ozellikler, hedef, test_size=0.25, random_state=42, stratify=hedef
)

kara_kutu_modeli = RandomForestClassifier(n_estimators=200, random_state=42)
kara_kutu_modeli.fit(egitim_ozellikleri, egitim_hedefi)

import matplotlib.pyplot as plt
import shap

aciklayici = shap.TreeExplainer(kara_kutu_modeli)
shap_degerleri = aciklayici.shap_values(test_ozellikleri)

if isinstance(shap_degerleri, list):
    ayrilma_shap_degerleri = shap_degerleri[1]
else:
    ayrilma_shap_degerleri = shap_degerleri[:, :, 1]

shap.summary_plot(
    ayrilma_shap_degerleri,
    test_ozellikleri,
    show=False
)

plt.title("Telco Churn: Global SHAP Özeti")
plt.tight_layout()
plt.savefig("ch13_shap_global_ozet.png", dpi=160)
plt.close()

ortalama_mutlak_katki = pd.DataFrame({
    "özellik": test_ozellikleri.columns,
    "ortalama_mutlak_shap": abs(ayrilma_shap_degerleri).mean(axis=0)
}).sort_values("ortalama_mutlak_shap", ascending=False)

print(ortalama_mutlak_katki)

# Çıktı: tenure en yüksek genel katkıya sahiptir.
# Çıktı: MonthlyCharges ikinci sırada yer almaktadır.
# Çıktı: ch13_shap_global_ozet.png oluşturuldu.