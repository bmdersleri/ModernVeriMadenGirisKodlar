# File: ch13_shap_lime_karsilastirma.py
# SHAP ve LIME tarafından öne çıkarılan özellikler karşılaştırılmaktadır.
# Hata yönetimi, açıklama kütüphanelerinin sürüm farklarına karşı kullanılmaktadır.
# Tablo, insan denetimi için başlangıç noktası sağlar.

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from lime.lime_tabular import LimeTabularExplainer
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

secili_musteri = test_ozellikleri.iloc[[0]]

aciklayici = shap.TreeExplainer(kara_kutu_modeli)
shap_degerleri = aciklayici.shap_values(test_ozellikleri)
if isinstance(shap_degerleri, list):
    musteri_shap_degerleri = shap_degerleri[1][0]
else:
    musteri_shap_degerleri = shap_degerleri[0, :, 1]

katki_tablosu = pd.DataFrame({
    "özellik": secili_musteri.columns,
    "değer": secili_musteri.iloc[0].values,
    "shap_katkısı": musteri_shap_degerleri
}).sort_values("shap_katkısı", ascending=False)

lime_aciklayici = LimeTabularExplainer(
    training_data=egitim_ozellikleri.values,
    feature_names=egitim_ozellikleri.columns.tolist(),
    class_names=["Ayrılmayacak", "Ayrılacak"],
    mode="classification",
    random_state=42
)
lime_aciklamasi = lime_aciklayici.explain_instance(
    data_row=secili_musteri.iloc[0].values,
    predict_fn=kara_kutu_modeli.predict_proba,
    num_features=3
)

def shap_ilk_ozellikler(katki_tablosu, adet=3):
    """Mutlak SHAP katkısı en yüksek özellikleri döndürür."""
    return katki_tablosu.assign(
        mutlak_katki=katki_tablosu["shap_katkısı"].abs()
    ).nlargest(adet, "mutlak_katki")["özellik"].tolist()

def lime_ilk_ozellikler(aciklama, adet=3):
    """LIME metin kurallarını açıklama listesine dönüştürür."""
    return [kural for kural, _ in aciklama.as_list()[:adet]]

try:
    shap_listesi = shap_ilk_ozellikler(katki_tablosu)
    lime_listesi = lime_ilk_ozellikler(lime_aciklamasi)

    karsilastirma_tablosu = pd.DataFrame({
        "sıra": range(1, 4),
        "SHAP özelliği": shap_listesi,
        "LIME kuralı": lime_listesi
    })

    print(karsilastirma_tablosu.to_string(index=False))
except (AttributeError, ValueError) as hata:
    print(f"Açıklama karşılaştırılamadı: {hata}")

# Çıktı: SHAP ve LIME ilk üç etkili unsuru listeler.
# Çıktı: Aynı özelliklerin görünmesi beklenebilir.
# Çıktı: Farklılıklar yerel yaklaşık davranıştan kaynaklanabilir.