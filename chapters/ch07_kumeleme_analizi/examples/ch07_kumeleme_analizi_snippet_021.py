# Dogru: gurultu oranini kontrol et, gerekirse eps'i artir
dbscanModeli = DBSCAN(eps=0.01, min_samples=5)
etiketler = dbscanModeli.fit_predict(veri)
gurultuOrani = list(etiketler).count(-1) / len(etiketler)
if gurultuOrani > 0.5:
    print("Uyari: eps degeri cok kucuk olabilir, kume bulunamadi")