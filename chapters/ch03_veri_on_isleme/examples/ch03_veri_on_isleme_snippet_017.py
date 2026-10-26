# Yanlış: eğitim ve testte ayrı fit -> sütun sayısı uyuşmazlığı riski
egitimKodlu = OneHotEncoder().fit_transform(egitimVerisi[["sozlesmeTuru"]])
testKodlu = OneHotEncoder().fit_transform(testVerisi[["sozlesmeTuru"]])
# farklı kategoriler olabilir