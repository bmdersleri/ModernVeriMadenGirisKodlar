# YANLIŞ: ham veri, farklı ölçeklerdeki sütunlarla doğrudan PCA'ya veriliyor
pcaModeli = PCA(n_components=5)
bilesenler = pcaModeli.fit_transform(ozniteliklerHam)  # ölçeklenmemiş veri