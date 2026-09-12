# Yanlis: tek bir k denenip karsilastirma yapilmadan karar verilmis
model = KMeans(n_clusters=4, n_init=10)
etiketler = model.fit_predict(veri)
skor = silhouette_score(veri, etiketler)
print("En iyi k=4!")  # karsilastirma yok, yanlis sonuc