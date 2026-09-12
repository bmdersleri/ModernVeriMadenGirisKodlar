# YANLIŞ: test verisi kendi kovaryans yapısıyla yeniden fit ediliyor
pcaModeli.fit(testVerisiOlcekli)
testBilesenleri = pcaModeli.transform(testVerisiOlcekli)