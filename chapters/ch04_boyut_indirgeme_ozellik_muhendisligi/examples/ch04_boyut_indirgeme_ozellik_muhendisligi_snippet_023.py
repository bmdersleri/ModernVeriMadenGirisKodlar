# YANLIŞ: yalnızca 20 örnekli küçük bir veri kümesinde varsayılan
# perplexity=30 kullanılıyor
kucukVeri = np.random.default_rng(42).normal(size=(20, 10))
tsneModeli = TSNE(n_components=2, perplexity=30, random_state=42)
izdusum = tsneModeli.fit_transform(kucukVeri)
# ValueError: perplexity (30) must be less than n_samples (20)