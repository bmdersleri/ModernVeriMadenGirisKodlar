# Parça: veri, ölçeklenmiş sayısal bir özellik matrisidir.
# Yanlış: eps çok küçük seçilmiş, sonuç kontrol edilmeden kullanılmış
dbscanModeli = DBSCAN(eps=0.01, min_samples=5)
etiketler = dbscanModeli.fit_predict(veri)
# etiketlerin tamamı -1 olabilir, fark edilmedi