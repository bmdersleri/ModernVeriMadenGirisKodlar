# Yanlış: test verisi kendi istatistiğiyle ölçekleniyor -> tutarsız ölçek
scaler.fit(egitimVerisi)
egitimOlcekli = scaler.transform(egitimVerisi)
scaler.fit(testVerisi)  # HATA: test üzerinde tekrar fit çağrılıyor
testOlcekli = scaler.transform(testVerisi)