# Kara kutu modelin genel önem değerleri hesaplanmaktadır.
# Bu değerler yön bilgisini içermez; yalnızca göreli etkiyi gösterir.
# Daha ayrıntılı yorum için SHAP kullanılmalıdır.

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

ozellik_onemleri = pd.Series(
    kara_kutu_modeli.feature_importances_,
    index=egitim_ozellikleri.columns
).sort_values(ascending=False)

for ozellik_adi, onem_degeri in ozellik_onemleri.items():
    print(f"{ozellik_adi}: {onem_degeri:.3f}")

# Çıktı: tenure: 0.546
# Çıktı: MonthlyCharges: 0.231
# Çıktı: TotalCharges: 0.223