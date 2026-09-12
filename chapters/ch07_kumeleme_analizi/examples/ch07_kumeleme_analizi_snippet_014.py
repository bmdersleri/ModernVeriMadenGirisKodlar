# Yanlis: k=1 icin silhouette tanimsizdir, hata firlatir
model = KMeans(n_clusters=1, n_init=10)
etiketler = model.fit_predict(veri)
skor = silhouette_score(veri, etiketler)  # ValueError firlatir