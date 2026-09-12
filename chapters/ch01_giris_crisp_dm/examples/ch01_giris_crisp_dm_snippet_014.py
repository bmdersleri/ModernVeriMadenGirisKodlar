# Sentetik veri kişisel bilgi içermez.
# Her satır bir gün-ürün gözlemini temsil eder.
# Dosya yolu pathlib ile güvenli biçimde kurulabilir.

from pathlib import Path
import pandas as pd

veriKlasoru = Path("veri")
veriDosyasi = veriKlasoru / "kafe_satislari.csv"

kafeVerisi = pd.DataFrame({
    "tarih": pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"]),
    "urun": ["Kahve", "Kahve", "Sandvic", "Sandvic"],
    "satis_adedi": [95, 110, 42, 30],
    "stok_tukendi": [False, True, False, False],
    "sinav_haftasi": [False, True, False, True]
})

print(kafeVerisi.head())
print("Eksik değerler:")
print(kafeVerisi.isna().sum())

# Çıktı:
# Dört satırlı kafe satış tablosu görüntülenir.
# Tüm sütunlarda eksik değer sayısı 0'dır.