# DOĞRU: perplexity, örnek sayısından küçük olacak şekilde ayarlanır
kucukVeri = np.random.default_rng(42).normal(size=(20, 10))
tsneModeli = TSNE(n_components=2, perplexity=5, random_state=42)
izdusum = tsneModeli.fit_transform(kucukVeri)  # şekil: (20, 2)