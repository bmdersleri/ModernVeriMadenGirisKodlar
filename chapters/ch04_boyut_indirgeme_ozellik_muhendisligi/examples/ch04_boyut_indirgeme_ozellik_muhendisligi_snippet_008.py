# DOĞRU: ortalama yalnızca eğitim kümesinden hesaplanır, test kümesine uygulanır
ortalamaUcretEgitim = egitimVerisi["aylikUcret"].mean()
egitimVerisi["ucretSapmasi"] = egitimVerisi["aylikUcret"] - ortalamaUcretEgitim
testVerisi["ucretSapmasi"] = testVerisi["aylikUcret"] - ortalamaUcretEgitim