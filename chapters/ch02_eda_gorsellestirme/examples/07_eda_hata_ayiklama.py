# CODE_META: id=ch02-07, validation_mode=runnable
# File: 07_eda_hata_ayiklama.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Geçersiz not metni sayısal olmayan değere dönüştürülür.
# Eksik çalışma saati medyan ile tamamlanır.
# Doğru sütun adıyla saçılım grafiği çizilir.
ogrenci_verisi = pd.DataFrame({
    "sinav_notu": ["85", "72", "bilinmiyor", "90"],
    "calisma_saati": [12, None, 15, 18]
})

ogrenci_verisi["sinav_notu"] = pd.to_numeric(
    ogrenci_verisi["sinav_notu"], errors="coerce"
)
ogrenci_verisi["calisma_saati"] = ogrenci_verisi[
    "calisma_saati"
].fillna(ogrenci_verisi["calisma_saati"].median())

temiz_veri = ogrenci_verisi.dropna(subset=["sinav_notu"])
print("Ortalama not:", temiz_veri["sinav_notu"].mean())

sns.scatterplot(data=temiz_veri, x="calisma_saati", y="sinav_notu")
plt.show()

# Beklenen Çıktı: Ortalama not 82.33 olur ve üç noktalı grafik çizilir.