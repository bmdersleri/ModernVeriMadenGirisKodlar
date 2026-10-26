# Dosya: 07_06_telco_churn_segmentasyon.py
# Amaç: Telco Churn verisinde K-Means + Silhouette ile müşteri segmentasyonu yapmak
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


# Veri, kitabın paylaşılan registry.yaml kaydındaki telco_churn_synthetic
# veri kümesinden (datasets/telco_churn_synthetic.csv) okunur.
telcoVerisi = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))

# Kümeleme için sayısal ve kategorik özellikleri seç (Churn kümelemeye girmez)
sayisalKolonlar = ["tenure", "MonthlyCharges", "TotalCharges"]
kategorikKolonlar = ["Contract", "InternetService"]

# Güvenlik adımı: özgün Telco verisinde TotalCharges boş metin içerebilir;
# sayıya çevrilemeyen satırlar atılır (bu sentetik veride eksik yoktur)
telcoVerisi["TotalCharges"] = pd.to_numeric(
    telcoVerisi["TotalCharges"], errors="coerce"
)
temizVeri = telcoVerisi.dropna(subset=sayisalKolonlar)

# Ön işleme hattını kur: sayısal ölçeklendirme + kategorik one-hot kodlama
onIslemeHatti = ColumnTransformer([
    ("sayisal", StandardScaler(), sayisalKolonlar),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), kategorikKolonlar),
])
islenmisMatris = onIslemeHatti.fit_transform(temizVeri)
print("İşlenmiş matris boyutu:", islenmisMatris.shape)

# Silhouette skoruyla k=2..6 arasında segment sayılarını karşılaştır
silhouetteSonuclari = {}
for kDegeri in range(2, 7):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    etiketler = model.fit_predict(islenmisMatris)
    silhouetteSonuclari[kDegeri] = round(
        float(silhouette_score(islenmisMatris, etiketler)), 4)
print("k -> silhouette:", silhouetteSonuclari)

enIyiK = max(silhouetteSonuclari, key=silhouetteSonuclari.get)
print(f"Seçilen segment sayısı: {enIyiK}, "
      f"silhouette skoru: {silhouetteSonuclari[enIyiK]:.4f}")

# Nihai modeli eğit ve segment etiketlerini veriye ekle
nihaiModel = KMeans(n_clusters=enIyiK, n_init=10, random_state=42)
temizVeri = temizVeri.copy()
temizVeri["segment"] = nihaiModel.fit_predict(islenmisMatris)

# Segment profillerini özetle (Churn yalnızca sonradan yorum için kullanılır)
segmentOzeti = temizVeri.groupby("segment").agg(
    musteriSayisi=("tenure", "size"),
    ortalamaSure=("tenure", "mean"),
    ortalamaAylikUcret=("MonthlyCharges", "mean"),
    churnOrani=("Churn", lambda x: (x == "Yes").mean()),
)
print(segmentOzeti.round(3))
# Çıktı: İşlenmiş matris boyutu: (2000, 9)
# Çıktı: k -> silhouette: {2: 0.2797, 3: 0.2661, 4: 0.2256, 5: 0.1996, 6: 0.1993}
# Çıktı: Seçilen segment sayısı: 2, silhouette skoru: 0.2797