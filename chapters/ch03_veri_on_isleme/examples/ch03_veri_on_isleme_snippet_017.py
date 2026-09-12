# Yanlis: egitim ve testte ayri fit -> sutun sayisi uyusmazligi riski
egitimKodlu = OneHotEncoder().fit_transform(egitimVerisi[["sozlesmeTuru"]])
testKodlu = OneHotEncoder().fit_transform(testVerisi[["sozlesmeTuru"]])
# farkli kategoriler olabilir