import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# Aykiri bir deger icermeyen, ancak eksiklik barindiran ornek fatura verisi
aylikFaturaVerisi = pd.DataFrame({
    "aylikFatura": [29.85, 56.95, np.nan, 42.30, 38.50, np.nan, 200.00, 45.00]
})

print("Doldurmadan once ortalama:", aylikFaturaVerisi["aylikFatura"].mean().round(2))

# Ortalama ile doldurma: ucuk degerlerden etkilenir
ortalamaImputer = SimpleImputer(strategy="mean")
ortalamaSonuc = ortalamaImputer.fit_transform(aylikFaturaVerisi)
print("Ortalama ile doldurma:", ortalamaSonuc.flatten().round(2))

# Medyan ile doldurma: ucuk degerlere karsi daha dayaniklidir
medyanImputer = SimpleImputer(strategy="median")
medyanSonuc = medyanImputer.fit_transform(aylikFaturaVerisi)
print("Medyan ile doldurma:", medyanSonuc.flatten().round(2))

# Kategorik sutunlar icin en sik gorulen deger (mod) kullanilir
sozlesmeVerisi = pd.DataFrame({"sozlesmeTuru": ["Aylik", "Aylik", None, "Bir Yillik"]})
modImputer = SimpleImputer(strategy="most_frequent")
modSonuc = modImputer.fit_transform(sozlesmeVerisi)
print("Mod ile doldurma:", modSonuc.flatten())

# Cikti:
# Doldurmadan once ortalama: 68.77
# Ortalama ile doldurma: [ 29.85  56.95  68.77  42.3   38.5   68.77 200.    45.  ]
# Medyan ile doldurma: [ 29.85  56.95  43.65  42.3   38.5   43.65 200.    45.  ]
# Mod ile doldurma: ['Aylik' 'Aylik' 'Aylik' 'Bir Yillik']