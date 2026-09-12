# DOĞRU: PCA yalnızca eğitim verisiyle fit edilir, test verisine sadece
# transform uygulanır
pcaModeli.fit(egitimVerisiOlcekli)
testBilesenleri = pcaModeli.transform(testVerisiOlcekli)