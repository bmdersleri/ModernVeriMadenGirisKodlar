# Yanlis: standartlastirilmamis veri uzerinde dirsek analizi
for kDegeri in range(1, 11):
    model = KMeans(n_clusters=kDegeri, n_init=10)
    model.fit(hamVeri)  # olcek sorunlu