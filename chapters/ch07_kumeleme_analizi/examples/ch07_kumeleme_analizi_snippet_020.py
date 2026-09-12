# Yanlis: eps cok kucuk secilmis, sonuc kontrol edilmeden kullanilmis
dbscanModeli = DBSCAN(eps=0.01, min_samples=5)
etiketler = dbscanModeli.fit_predict(veri)
# etiketlerin tamami -1 olabilir, fark edilmedi