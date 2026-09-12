# DOĞRU: önce standardizasyon, sonra PCA
olcekleyici = StandardScaler()
ozniteliklerOlcekli = olcekleyici.fit_transform(ozniteliklerHam)
pcaModeli = PCA(n_components=5)
bilesenler = pcaModeli.fit_transform(ozniteliklerOlcekli)