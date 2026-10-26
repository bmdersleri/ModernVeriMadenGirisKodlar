# Doğru: önce ayır, imputer'ı yalnızca eğitim verisiyle fit et
egitim, test = train_test_split(tumVeri, test_size=0.2, random_state=42)
imputer = SimpleImputer(strategy="median")
egitim["aylikFatura"] = imputer.fit_transform(egitim[["aylikFatura"]])
test["aylikFatura"] = imputer.transform(test[["aylikFatura"]])  # yalnızca transform