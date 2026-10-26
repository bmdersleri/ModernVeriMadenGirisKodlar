# Parça: veri, ölçeklenmiş sayısal bir özellik matrisidir.
# Doğru: bir aralığı tarayıp karşılaştırmalı karar ver
sonuclar = {}
for kDegeri in range(2, 8):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    etiketler = model.fit_predict(veri)
    sonuclar[kDegeri] = silhouette_score(veri, etiketler)
enIyiK = max(sonuclar, key=sonuclar.get)