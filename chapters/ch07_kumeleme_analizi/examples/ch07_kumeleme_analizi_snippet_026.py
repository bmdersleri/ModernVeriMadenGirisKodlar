# Parça: veri, ölçeklenmiş sayısal bir özellik matrisidir.
# Yanlış: tek bir k denenip karşılaştırma yapılmadan karar verilmiş
model = KMeans(n_clusters=4, n_init=10)
etiketler = model.fit_predict(veri)
skor = silhouette_score(veri, etiketler)
print("En iyi k=4!")  # karşılaştırma yok, yanlış sonuç