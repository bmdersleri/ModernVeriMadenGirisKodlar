# Dosya: 07_06_telco_churn_segmentasyon.py
# Amac: Telco Churn verisinde K-Means + Silhouette ile musteri segmentasyonu yapmak
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


# Veri, kitabin paylasilan registry.yaml kaydindaki telco_churn_synthetic
# veri kumesinden (datasets/telco_churn_synthetic.csv) okunur.
telcoVerisi = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))

# Kumeleme icin sayisal ve kategorik ozellikleri sec
sayisalKolonlar = ["tenure", "MonthlyCharges", "TotalCharges"]
kategorikKolonlar = ["Contract", "InternetService"]

# Eksik degerleri temizle (TotalCharges bazen bos string icerir)
telcoVerisi["TotalCharges"] = pd.to_numeric(
    telcoVerisi["TotalCharges"], errors="coerce"
)
temizVeri = telcoVerisi.dropna(subset=sayisalKolonlar)

# On isleme hattini kur: sayisal olceklendirme + kategorik one-hot kodlama
onIslemeHatti = ColumnTransformer([
    ("sayisal", StandardScaler(), sayisalKolonlar),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), kategorikKolonlar),
])
islenmisMatris = onIslemeHatti.fit_transform(temizVeri)

# Silhouette skoruyla k=2..6 arasinda en uygun segment sayisini bul
silhouetteSonuclari = {}
for kDegeri in range(2, 7):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    etiketler = model.fit_predict(islenmisMatris)
    silhouetteSonuclari[kDegeri] = silhouette_score(islenmisMatris, etiketler)

enIyiK = max(silhouetteSonuclari, key=silhouetteSonuclari.get)
print(
    f"Secilen segment sayisi: {enIyiK}, "
    f"silhouette skoru: {silhouetteSonuclari[enIyiK]:.4f}"
)
# Cikti: Secilen segment sayisi: 2, silhouette skoru: 0.2797

# Nihai modeli egit ve segment etiketlerini veriye ekle
nihaiModel = KMeans(n_clusters=enIyiK, n_init=10, random_state=42)
temizVeri = temizVeri.copy()
temizVeri["segment"] = nihaiModel.fit_predict(islenmisMatris)

# Segment profillerini ozetle
segmentOzeti = temizVeri.groupby("segment")[sayisalKolonlar + ["Churn"]].agg(
    ortalamaSure=("tenure", "mean"),
    ortalamaAylikUcret=("MonthlyCharges", "mean"),
    churnOrani=("Churn", lambda x: (x == "Yes").mean()),
)
print(segmentOzeti)
# Cikti:
#          ortalamaSure  ortalamaAylikUcret  churnOrani
# segment
# 0           54.878132           83.752779    0.194761
# 1           22.113191           70.995490    0.319964