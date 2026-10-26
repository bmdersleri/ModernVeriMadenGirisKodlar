# Doğru: tek encoder, yalnızca eğitimde fit edilir
encoder = OneHotEncoder(handle_unknown="ignore")
egitimKodlu = encoder.fit_transform(egitimVerisi[["sozlesmeTuru"]])
testKodlu = encoder.transform(testVerisi[["sozlesmeTuru"]])