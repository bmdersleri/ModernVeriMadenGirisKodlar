# Dogru: scaler sadece egitim verisiyle ogrenir
scaler.fit(egitimVerisi)
egitimOlcekli = scaler.transform(egitimVerisi)
testOlcekli = scaler.transform(testVerisi)  # ayni scaler, sadece transform