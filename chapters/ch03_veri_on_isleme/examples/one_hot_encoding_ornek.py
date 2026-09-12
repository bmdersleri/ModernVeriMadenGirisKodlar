import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# Uc farkli kategori iceren sozlesme turu sutunu
sozlesmeVerisi = pd.DataFrame(
    {"sozlesmeTuru": ["Aylik", "Bir Yillik", "Iki Yillik", "Aylik"]}
)

# handle_unknown="ignore": egitimde gorulmemis kategoriyle karsilasilirsa hata vermez
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
kodlanmisVeri = encoder.fit_transform(sozlesmeVerisi)

# Kodlanmis sutun adlari get_feature_names_out() ile okunabilir hale getiriliyor
sutunAdlari = encoder.get_feature_names_out(["sozlesmeTuru"])
print("Kodlanmis sutunlar:", list(sutunAdlari))
print(pd.DataFrame(kodlanmisVeri, columns=sutunAdlari))

# Egitimde gorulmemis bir kategori (Ozel Anlasma) transform sirasinda tum sifir uretir
yeniVeri = pd.DataFrame({"sozlesmeTuru": ["Ozel Anlasma"]})
print("\nBilinmeyen kategori sonucu:", encoder.transform(yeniVeri))

# Cikti:
# Kodlanmis sutunlar: ['sozlesmeTuru_Aylik', 'sozlesmeTuru_Bir Yillik',
# 'sozlesmeTuru_Iki Yillik']
#    sozlesmeTuru_Aylik  sozlesmeTuru_Bir Yillik  sozlesmeTuru_Iki Yillik
# 0                 1.0                      0.0                      0.0
# ...
# Bilinmeyen kategori sonucu: [[0. 0. 0.]]