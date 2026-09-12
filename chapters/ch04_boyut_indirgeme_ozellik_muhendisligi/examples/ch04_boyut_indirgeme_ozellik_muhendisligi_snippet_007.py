# YANLIŞ: ortalama tüm veri kümesi (eğitim + test) üzerinden hesaplanıyor
ortalamaUcret = tumVeri["aylikUcret"].mean()
tumVeri["ucretSapmasi"] = tumVeri["aylikUcret"] - ortalamaUcret