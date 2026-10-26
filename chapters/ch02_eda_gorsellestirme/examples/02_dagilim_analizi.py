# CODE_META: id=ch02-02, validation_mode=runnable
# File: 02_dagilim_analizi.py

import pandas as pd
import matplotlib.pyplot as plt

# Aynı öğrenci bağlamı kullanılarak çalışma saatleri incelenir.
# Ortalama, medyan ve yayılım birlikte hesaplanır.
# Histogram değerlerin hangi aralıkta toplandığını gösterir.
ogrenci_verisi = pd.DataFrame({
    "calisma_saati": [8, 10, 12, 12, 14, 15, 18, 20, 25, 30],
    "sinav_notu": [58, 62, 68, 70, 72, 74, 88, 82, 95, 91]
})

ortalama_saat = ogrenci_verisi["calisma_saati"].mean()
medyan_saat = ogrenci_verisi["calisma_saati"].median()
standart_sapma = ogrenci_verisi["calisma_saati"].std()

print(f"Ortalama çalışma saati: {ortalama_saat:.2f}")
print(f"Medyan çalışma saati: {medyan_saat:.2f}")
print(f"Standart sapma: {standart_sapma:.2f}")

plt.hist(ogrenci_verisi["calisma_saati"], bins=5,
         color="steelblue", edgecolor="black")
plt.axvline(ortalama_saat, color="red", label="Ortalama")
plt.axvline(medyan_saat, color="green", label="Medyan")
plt.title("Haftalık çalışma saati dağılımı")
plt.xlabel("Çalışma saati")
plt.ylabel("Öğrenci sayısı")
plt.legend()
plt.show()

# Çıktı:
# Ortalama çalışma saati: 16.40
# Medyan çalışma saati: 14.50
# Standart sapma: 6.93