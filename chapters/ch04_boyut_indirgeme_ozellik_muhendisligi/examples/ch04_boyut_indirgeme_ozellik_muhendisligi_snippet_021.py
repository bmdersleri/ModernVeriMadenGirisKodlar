# YANLIŞ: yalnızca 20 örnekli küçük bir veri kümesinde varsayılan
# perplexity=30 kullanılıyor
kucukVeri = veri[:20]
tsneModeli = TSNE(n_components=2, perplexity=30, random_state=42)
izdusum = tsneModeli.fit_transform(kucukVeri)  # uyarı/anlamsız sonuç