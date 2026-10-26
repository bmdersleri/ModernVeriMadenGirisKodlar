import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# Üç farklı kategori içeren sözleşme türü sütunu
sozlesmeVerisi = pd.DataFrame(
    {"sozlesmeTuru": ["Aylık", "Bir Yıllık", "İki Yıllık", "Aylık"]}
)

# handle_unknown="ignore": eğitimde görülmemiş kategoriyle karşılaşılırsa hata vermez
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
kodlanmisVeri = encoder.fit_transform(sozlesmeVerisi)

# Kodlanmış sütun adları get_feature_names_out() ile okunabilir hâle getiriliyor
sutunAdlari = encoder.get_feature_names_out(["sozlesmeTuru"])
print("Kodlanmış sütunlar:")
print(", ".join(sutunAdlari))
print(pd.DataFrame(kodlanmisVeri, columns=sutunAdlari))

# Eğitimde görülmemiş bir kategori (Özel Anlaşma) transform sırasında tüm sıfır üretir
yeniVeri = pd.DataFrame({"sozlesmeTuru": ["Özel Anlaşma"]})
print("\nBilinmeyen kategori sonucu:", encoder.transform(yeniVeri))

# Çıktı:
# Kodlanmış sütunlar:
# sozlesmeTuru_Aylık, sozlesmeTuru_Bir Yıllık, sozlesmeTuru_İki Yıllık
#    sozlesmeTuru_Aylık  sozlesmeTuru_Bir Yıllık  sozlesmeTuru_İki Yıllık
# 0                 1.0                      0.0                      0.0
# 1                 0.0                      1.0                      0.0
# 2                 0.0                      0.0                      1.0
# 3                 1.0                      0.0                      0.0
#
# Bilinmeyen kategori sonucu: [[0. 0. 0.]]