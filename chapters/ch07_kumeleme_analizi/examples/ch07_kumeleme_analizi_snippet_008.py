# Yanlis: olcek farki uzakligi carpitiyor
from sklearn.cluster import KMeans
kumeleme = KMeans(n_clusters=3)
# aylik_ucret (0-500) ile hizmet_sayisi (0-10) ayni agirlikta degil
kumeleme.fit(hamVeri)