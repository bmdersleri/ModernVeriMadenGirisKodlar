# Dosya: KumelemeHatali.py
from sklearn.cluster import Kmeans
from sklearn.metrics import silhouette_score
import pandas as pd

# Küçük örnek müşteri tablosu (gerçek projede pd.read_csv ile okunur)
veri = pd.DataFrame({
    "yas": [23, 25, 31, 45, 52, 48, 36, 29, 61, 58],
    "aylik_harcama": [120, 150, 135, 480, 520, 455, 300, 140, 610, 590],
    "sehir": ["Ankara", "İzmir", "Ankara", "İstanbul", "İstanbul",
              "İzmir", "Ankara", "İzmir", "İstanbul", "İstanbul"],
})

# Kategorik sütun doğrudan kullanılıyor
ozellikler = veri[["yas", "aylik_harcama", "sehir"]]

model = Kmeans(n_clusters=1, n_init=10)
etiketler = model.fit_predict(ozellikler)

skor = silhouette_score(ozellikler, etiketler)
print("Silhouette skoru:" + skor)

merkezler = model.cluster_center_
print(merkezler)