# CODE_META: id=ch02-05, validation_mode=runnable
# File: 05_kutu_grafigi.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Her bölüm için birden fazla sınav notu hazırlanır.
# Kutu grafiği grupların medyan ve yayılımlarını karşılaştırır.
# Düşük değer, incelenmesi gereken aykırı gözlem olabilir.
ogrenci_verisi = pd.DataFrame({
    "bolum": ["Bilgisayar"] * 5 + ["Elektrik"] * 5,
    "sinav_notu": [70, 74, 78, 82, 98, 55, 68, 72, 76, 80]
})

sns.boxplot(data=ogrenci_verisi, x="bolum", y="sinav_notu",
            palette="pastel")
plt.title("Bölümlere göre sınav notları")
plt.xlabel("Bölüm")
plt.ylabel("Sınav notu")
plt.show()

# Çıktı: Bölümlerin medyanı ve not yayılımı karşılaştırılır.