# Yanlis: test verisi kendi istatistigiyle olcekleniyor -> tutarsiz olcek
scaler.fit(egitimVerisi)
egitimOlcekli = scaler.transform(egitimVerisi)
scaler.fit(testVerisi)  # HATA: test uzerinde tekrar fit cagriliyor
testOlcekli = scaler.transform(testVerisi)