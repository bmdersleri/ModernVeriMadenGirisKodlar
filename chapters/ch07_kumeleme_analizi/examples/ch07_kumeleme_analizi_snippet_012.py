# Parça: hamVeri, aylık ücret ve hizmet sayısı sütunlu bir tablodur.
# Yanlış: ölçek farkı uzaklığı çarpıtıyor
from sklearn.cluster import KMeans
kumeleme = KMeans(n_clusters=3)
# aylik_ucret (0-500) ile hizmet_sayisi (0-10) aynı ağırlıkta değil
kumeleme.fit(hamVeri)