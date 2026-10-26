import pandas as pd

# Hatalı: Bölüm adları histogramda sayısal dağılım gibi ele alınır.
# plt.hist(ogrenci_verisi["bolum"])

# Doğru: Kategorik frekanslar çubuk grafiğiyle gösterilir.
bolum_sayilari = pd.Series(["Bilgisayar", "Elektrik", "Bilgisayar"]).value_counts()
bolum_sayilari.plot(kind="bar")

# Çıktı: Her bölüm için öğrenci sayısını gösteren çubuklar oluşur.