# CODE_META: id=ch02-05, validation_mode=runnable
# File: 05_kutu_grafigi.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Her bölüm için birden fazla sınav notu hazırlanır.
# Kutu grafiği grupların medyan ve yayılımlarını karşılaştırır.
# Bilgisayar'daki 98 ve Elektrik'teki 55, çitlerin dışında kalan aykırı gözlemlerdir.
ogrenci_verisi = pd.DataFrame({
    "bolum": ["Bilgisayar"] * 5 + ["Elektrik"] * 5,
    "sinav_notu": [70, 74, 78, 82, 98, 55, 68, 72, 76, 80]
})

# Grafiğin kullandığı çeyrekler ve 1,5 × IQR çitleri elle hesaplanır.
for bolum, notlar in ogrenci_verisi.groupby("bolum")["sinav_notu"]:
    q1, q3 = notlar.quantile(0.25), notlar.quantile(0.75)
    iqr = q3 - q1
    alt_cit, ust_cit = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    aykiri = notlar[(notlar < alt_cit) | (notlar > ust_cit)].tolist()
    print(f"{bolum:<10}: Q1={q1:.0f} Q3={q3:.0f} IQR={iqr:.0f} "
          f"çitler=[{alt_cit:.0f}, {ust_cit:.0f}] aykırı={aykiri}")

sns.boxplot(data=ogrenci_verisi, x="bolum", y="sinav_notu",
            hue="bolum", palette="pastel", legend=False)
plt.title("Bölümlere göre sınav notları")
plt.xlabel("Bölüm")
plt.ylabel("Sınav notu")
plt.show()

# Çıktı:
# Bilgisayar: Q1=74 Q3=82 IQR=8 çitler=[62, 94] aykırı=[98]
# Elektrik  : Q1=68 Q3=76 IQR=8 çitler=[56, 88] aykırı=[55]