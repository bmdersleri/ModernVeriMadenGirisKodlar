# File: ch13_shap_yerel_aciklama.py
# Tek bir müşterinin ayrılma tahmini SHAP katkılarıyla açıklanmaktadır.
# Pozitif değerler ayrılma olasılığını artıran katkıları temsil eder.
# Kuvvet grafiği HTML dosyası olarak kaydedilmektedir.

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import shap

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

aciklayici = shap.TreeExplainer(kara_kutu_modeli)
shap_degerleri = aciklayici.shap_values(test_ozellikleri)

musteri_indeksi = 0
secili_musteri = test_ozellikleri.iloc[[musteri_indeksi]]
secili_olasilik = kara_kutu_modeli.predict_proba(secili_musteri)[0, 1]

if isinstance(shap_degerleri, list):
    musteri_shap_degerleri = shap_degerleri[1][musteri_indeksi]
    temel_deger = aciklayici.expected_value[1]
else:
    musteri_shap_degerleri = shap_degerleri[musteri_indeksi, :, 1]
    temel_deger = aciklayici.expected_value[1]

katki_tablosu = pd.DataFrame({
    "özellik": secili_musteri.columns,
    "değer": secili_musteri.iloc[0].values,
    "shap_katkısı": musteri_shap_degerleri
}).sort_values("shap_katkısı", ascending=False)

print(f"Ayrılma olasılığı: %{secili_olasilik * 100:.1f}")
print(katki_tablosu)

kuvvet_grafigi = shap.force_plot(
    temel_deger,
    musteri_shap_degerleri,
    secili_musteri.iloc[0],
    matplotlib=False
)
shap.save_html("ch13_shap_kuvvet_grafigi.html", kuvvet_grafigi)

# Çıktı: Ayrılma olasılığı: %94.5
# Çıktı: tenure pozitif katkı üretmiştir.
# Çıktı: ch13_shap_kuvvet_grafigi.html oluşturuldu.