import pandas as pd

# Cogu deger makul araliktayken bir gozlem belirgin sekilde yuksek
aylikFaturaVerisi = pd.Series([29.85, 56.95, 42.30, 38.50, 45.00, 60.20, 51.10, 480.00])

# Birinci ve ucuncu ceyrekler quantile() ile hesaplaniyor
birinciCeyrek = aylikFaturaVerisi.quantile(0.25)
ucuncuCeyrek = aylikFaturaVerisi.quantile(0.75)
iqrDegeri = ucuncuCeyrek - birinciCeyrek

# Tukey'in 1.5 x IQR kurali ile alt ve ust sinirlar turetiliyor
altSinir = birinciCeyrek - 1.5 * iqrDegeri
ustSinir = ucuncuCeyrek + 1.5 * iqrDegeri
print(f"Alt sinir: {altSinir:.2f}, Ust sinir: {ustSinir:.2f}")

# Boolean maskeleme ile sinirlarin disindaki gozlemler isaretleniyor
aykiriMaske = (aylikFaturaVerisi < altSinir) | (aylikFaturaVerisi > ustSinir)
print("Aykiri gozlemler:")
print(aylikFaturaVerisi[aykiriMaske])

# Cikti:
# Alt sinir: 16.73, Ust sinir: 82.38
# Aykiri gozlemler:
# 7    480.0
# dtype: float64