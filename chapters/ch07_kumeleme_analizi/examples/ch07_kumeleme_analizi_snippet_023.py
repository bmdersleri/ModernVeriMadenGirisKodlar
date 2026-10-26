# Parça: veri, ölçeklenmiş sayısal bir özellik matrisidir.
# Doğru: gürültü oranını kontrol et, gerekirse eps'i artır
dbscanModeli = DBSCAN(eps=0.01, min_samples=5)
etiketler = dbscanModeli.fit_predict(veri)
gurultuOrani = list(etiketler).count(-1) / len(etiketler)
if gurultuOrani > 0.5:
    print("Uyarı: eps değeri çok küçük olabilir, küme bulunamadı")