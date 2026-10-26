# Parça: hamVeri, ölçeklenmemiş sayısal sütunlardan oluşan bir tablodur.
# Yanlış: standartlaştırma olmadan eps seçimi anlamsızdır
dbscanModeli = DBSCAN(eps=0.3, min_samples=5)
dbscanModeli.fit(hamVeri)  # özellikler farklı ölçeklerde