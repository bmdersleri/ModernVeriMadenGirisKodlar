# YANLIŞ: t-SNE nesnesinde transform metodu yok, bu kod hata fırlatır
tsneModeli = TSNE(n_components=2, random_state=42)
egitimIzdusumu = tsneModeli.fit_transform(egitimVerisi)
yeniIzdusum = tsneModeli.transform(yeniMusteriVerisi)  # AttributeError