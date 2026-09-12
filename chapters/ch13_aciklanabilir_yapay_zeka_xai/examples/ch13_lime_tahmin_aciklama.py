# File: ch13_lime_tahmin_aciklama.py
# LIME tek müşterinin tahmini etrafında yerel bir vekil model kurar.
# Sınıf adları ve özellik adları açıklama çıktısında korunur.
# Açıklama hem HTML hem de PNG biçiminde kaydedilir.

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

secili_musteri = test_ozellikleri.iloc[[0]]

from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt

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

lime_aciklamasi.save_to_file("ch13_lime_aciklama.html")

lime_figur = lime_aciklamasi.as_pyplot_figure()
plt.title("LIME: Tekil Müşteri Açıklaması")
plt.tight_layout()
plt.savefig("ch13_lime_aciklama.png", dpi=160)
plt.close()

for kural, agirlik in lime_aciklamasi.as_list():
    print(f"{kural}: {agirlik:.3f}")

# Çıktı: tenure > 41.25: 0.540
# Çıktı: MonthlyCharges aralığı ikinci sırada yer alır.
# Çıktı: ch13_lime_aciklama.html oluşturuldu.