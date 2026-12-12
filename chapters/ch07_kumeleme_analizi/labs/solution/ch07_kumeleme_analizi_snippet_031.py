# Dosya: KumelemeDuzeltilmis.py
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
import pandas as pd

# Küçük örnek müşteri tablosu (gerçek projede pd.read_csv ile okunur)
veri = pd.DataFrame({
    "yas": [23, 25, 31, 45, 52, 48, 36, 29, 61, 58],
    "aylik_harcama": [120, 150, 135, 480, 520, 455, 300, 140, 610, 590],
    "sehir": ["Ankara", "İzmir", "Ankara", "İstanbul", "İstanbul",
              "İzmir", "Ankara", "İzmir", "İstanbul", "İstanbul"],
})

# Sayısal ve kategorik sütunları ayrı işle
sayisalSutunlar = ["yas", "aylik_harcama"]
kategorikSutunlar = ["sehir"]

onIsleme = ColumnTransformer([
    ("sayisal", StandardScaler(), sayisalSutunlar),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), kategorikSutunlar),
])
islenmisOzellikler = onIsleme.fit_transform(veri)

# k=1 yerine anlamlı bir k aralığından en iyisini seç
sonuclar = {}
for kDegeri in range(2, 6):
    modelDeneme = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    etiketDeneme = modelDeneme.fit_predict(islenmisOzellikler)
    sonuclar[kDegeri] = silhouette_score(islenmisOzellikler, etiketDeneme)

enIyiK = max(sonuclar, key=sonuclar.get)
model = KMeans(n_clusters=enIyiK, n_init=10, random_state=42)
etiketler = model.fit_predict(islenmisOzellikler)

skor = silhouette_score(islenmisOzellikler, etiketler)
print(f"Seçilen k: {enIyiK}, silhouette skoru: {skor:.4f}")

merkezler = model.cluster_centers_
print("Merkez matrisi boyutu:", merkezler.shape)
# Çıktı: Seçilen k: 2, silhouette skoru: 0.5809
# Çıktı: Merkez matrisi boyutu: (2, 5)