import pandas as pd

# Çoğu değer makul aralıktayken bir gözlem belirgin şekilde yüksek
aylikFaturaVerisi = pd.Series([29.85, 56.95, 42.30, 38.50, 45.00, 60.20, 51.10, 480.00])

# Birinci ve üçüncü çeyrekler quantile() ile hesaplanıyor
birinciCeyrek = aylikFaturaVerisi.quantile(0.25)
ucuncuCeyrek = aylikFaturaVerisi.quantile(0.75)
iqrDegeri = ucuncuCeyrek - birinciCeyrek

# Tukey'in 1.5 x IQR kuralı ile alt ve üst sınırlar türetiliyor
altSinir = birinciCeyrek - 1.5 * iqrDegeri
ustSinir = ucuncuCeyrek + 1.5 * iqrDegeri
print(f"Alt sınır: {altSinir:.2f}, Üst sınır: {ustSinir:.2f}")

# Boolean maskeleme ile sınırların dışındaki gözlemler işaretleniyor
aykiriMaske = (aylikFaturaVerisi < altSinir) | (aylikFaturaVerisi > ustSinir)
print("Aykırı gözlemler:")
print(aylikFaturaVerisi[aykiriMaske])

# Çıktı:
# Alt sınır: 16.73, Üst sınır: 82.38
# Aykırı gözlemler:
# 7    480.0
# dtype: float64