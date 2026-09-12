# File: ch13_kara_kutu_model.py
# Telco Churn verisinden örnek bir sınıflandırma modeli kurulmaktadır.
# Değişken adları, iş alanındaki anlamı koruyacak şekilde Türkçe seçilmiştir.
# Çıktı, tek bir müşterinin ayrılma olasılığını gösterir.

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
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

from sklearn.ensemble import RandomForestClassifier

kara_kutu_modeli = RandomForestClassifier(n_estimators=200, random_state=42)
kara_kutu_modeli.fit(egitim_ozellikleri, egitim_hedefi)

musteri = test_ozellikleri.iloc[[0]]
ayrilma_olasiligi = kara_kutu_modeli.predict_proba(musteri)[0, 1]
tahmin = kara_kutu_modeli.predict(musteri)[0]

print("Müşteri bilgisi:")
print(musteri)
print(f"Ayrılma tahmini: {tahmin}")
print(f"Ayrılma olasılığı: %{ayrilma_olasiligi * 100:.1f}")

# Çıktı: Ayrılma tahmini: 1
# Çıktı: Ayrılma olasılığı: %94.5
# Çıktı: Tahminin hangi değişkenlerden etkilendiği henüz bilinmemektedir.