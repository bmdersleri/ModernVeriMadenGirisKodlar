# File: KumelemeDuzeltilmis.python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
import pandas as pd

veri = pd.read_csv("musteri_verisi.csv")

# Sayisal ve kategorik sutunlari ayri isle
sayisalSutunlar = ["yas", "aylik_harcama"]
kategorikSutunlar = ["sehir"]

onIsleme = ColumnTransformer([
    ("sayisal", StandardScaler(), sayisalSutunlar),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), kategorikSutunlar),
])
islenmisOzellikler = onIsleme.fit_transform(veri)

# k=1 yerine anlamli bir k araligindan en iyisini sec
sonuclar = {}
for kDegeri in range(2, 6):
    modelDeneme = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    etiketDeneme = modelDeneme.fit_predict(islenmisOzellikler)
    sonuclar[kDegeri] = silhouette_score(islenmisOzellikler, etiketDeneme)

enIyiK = max(sonuclar, key=sonuclar.get)
model = KMeans(n_clusters=enIyiK, n_init=10, random_state=42)
etiketler = model.fit_predict(islenmisOzellikler)

skor = silhouette_score(islenmisOzellikler, etiketler)
print(f"Silhouette skoru: {skor:.4f}")

merkezler = model.cluster_centers_
print(merkezler)
# Beklenen Cikti: Silhouette skoru: 0.3842 (ornek deger, veriye gore degisir)
# ardindan merkez koordinatlarini iceren bir numpy dizisi yazdirilir