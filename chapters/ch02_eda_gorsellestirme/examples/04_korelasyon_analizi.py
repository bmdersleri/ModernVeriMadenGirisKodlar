# CODE_META: id=ch02-04, validation_mode=runnable
# File: 04_korelasyon_analizi.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Sayısal değişkenler aynı öğrenci gözlemlerinden alınır.
# Çalışma saatinin notla ilişkisi saçılım grafiğiyle incelenir.
# Eğilim çizgisi ilişki yönünü görselleştirir.
ogrenci_verisi = pd.DataFrame({
    "calisma_saati": [8, 10, 12, 15, 18, 20, 25],
    "devamsizlik_gunu": [10, 8, 7, 5, 4, 3, 1],
    "sinav_notu": [58, 62, 68, 75, 82, 86, 94]
})

korelasyon = ogrenci_verisi["calisma_saati"].corr(
    ogrenci_verisi["sinav_notu"]
)
print(f"Çalışma saati-not korelasyonu: {korelasyon:.3f}")

sns.regplot(data=ogrenci_verisi, x="calisma_saati", y="sinav_notu")
plt.title("Çalışma saati ve sınav notu ilişkisi")
plt.xlabel("Haftalık çalışma saati")
plt.ylabel("Sınav notu")
plt.show()

# Çıktı: Çalışma saati-not korelasyonu: 0.995