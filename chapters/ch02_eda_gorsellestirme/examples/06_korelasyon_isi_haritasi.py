# CODE_META: id=ch02-06, validation_mode=runnable
# File: 06_korelasyon_isi_haritasi.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Sadece sayısal değişkenler korelasyon matrisine alınır.
# Renk yoğunluğu ilişkinin yönünü ve gücünü gösterir.
# Anotasyonlar her hücreye katsayıyı yazar.
ogrenci_verisi = pd.DataFrame({
    "calisma_saati": [8, 10, 12, 15, 18, 20],
    "devamsizlik_gunu": [10, 8, 7, 5, 4, 2],
    "sinav_notu": [58, 63, 68, 77, 84, 90],
    "uyku_saati": [5, 6, 6, 7, 7, 8]
})

korelasyon_matrisi = ogrenci_verisi.corr(numeric_only=True)

sns.heatmap(korelasyon_matrisi, annot=True, cmap="coolwarm",
            vmin=-1, vmax=1, fmt=".3f")
plt.title("Öğrenci değişkenleri korelasyon ısı haritası")
plt.show()

# Çıktı: Katsayıları üç basamakla yazılmış 4 × 4 ısı haritası (Şekil 2.7).