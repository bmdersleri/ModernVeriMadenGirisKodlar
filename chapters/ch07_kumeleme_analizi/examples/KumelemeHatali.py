# File: KumelemeHatali.python
from sklearn.cluster import Kmeans
from sklearn.metrics import silhouette_score
import pandas as pd

veri = pd.read_csv("musteri_verisi.csv")

# Kategorik sutun dogrudan kullaniliyor
ozellikler = veri[["yas", "aylik_harcama", "sehir"]]

model = Kmeans(n_clusters=1, n_init=10)
etiketler = model.fit_predict(ozellikler)

skor = silhouette_score(ozellikler, etiketler)
print("Silhouette skoru:" + skor)

merkezler = model.cluster_center_
print(merkezler)