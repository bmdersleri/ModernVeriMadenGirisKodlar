# Kafe satış kayıtlarını temsil eden küçük bir veri kümesi oluşturulur.
# Her sözlük, bir gün ve ürün için satış bilgisini saklar.
# Çıktı, ürün türüne göre ortalama satış miktarını gösterir.

import pandas as pd

satisKayitlari = pd.DataFrame({
    "urun": ["Kahve", "Kahve", "Sandvic", "Sandvic"],
    "satis_adedi": [85, 110, 42, 31],
    "sinav_haftasi": [False, True, False, True]
})

urunOrtalamalari = satisKayitlari.groupby("urun")["satis_adedi"].mean()
print(urunOrtalamalari)

# Çıktı:
# urun
# Kahve      97.5
# Sandvic    36.5
# Name: satis_adedi, dtype: float64