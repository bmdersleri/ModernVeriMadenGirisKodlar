# Parça: veri, ölçeklenmiş sayısal bir özellik matrisidir.
# Yanlış: k=1 için silhouette tanımsızdır, hata fırlatır
model = KMeans(n_clusters=1, n_init=10)
etiketler = model.fit_predict(veri)
skor = silhouette_score(veri, etiketler)  # ValueError fırlatır