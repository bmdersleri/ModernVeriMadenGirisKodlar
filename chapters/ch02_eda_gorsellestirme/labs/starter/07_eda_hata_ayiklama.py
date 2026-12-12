# Validation: review_only
# CODE_META: id=ch02-07-hatali, validation_mode=review_only
# File: 07_eda_hata_ayiklama.py

import pandas as pd
import seaborn as sns

# Not sütunu metin olarak oluşturulmuştur.
# Eksik değer ve yanlış sütun adı bulunmaktadır.
# Grafik öncesinde sayısal dönüşüm gerekir.
ogrenci_verisi = pd.DataFrame({
    "sinav_notu": ["85", "72", "bilinmiyor", "90"],
    "calisma_saati": [12, None, 15, 18]
})

ogrenci_verisi["sinav_notu"].mean()
sns.scatterplot(data=ogrenci_verisi, x="calismaSaati", y="sinav_notu")
print(ogrenci_verisi["calisma_saati"].median())

# Çıktı: Kod hata üretir.