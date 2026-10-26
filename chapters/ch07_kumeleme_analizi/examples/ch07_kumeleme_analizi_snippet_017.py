# Parça: veri, ölçeklenmiş sayısal bir özellik matrisidir.
# Doğru: k aralığını 2'den başlat
for kDegeri in range(2, 9):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    etiketler = model.fit_predict(veri)
    skor = silhouette_score(veri, etiketler)