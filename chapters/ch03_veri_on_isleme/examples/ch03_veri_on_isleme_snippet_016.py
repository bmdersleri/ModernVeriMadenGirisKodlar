# Doğru: scaler yalnızca eğitim verisiyle öğrenir
scaler.fit(egitimVerisi)
egitimOlcekli = scaler.transform(egitimVerisi)
testOlcekli = scaler.transform(testVerisi)  # aynı scaler, yalnızca transform