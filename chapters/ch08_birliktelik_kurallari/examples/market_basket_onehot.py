# market_basket_analiz.py — Blok 2: One-hot işlem-öğe matrisine dönüştürme
# (Bu blok bağımsız çalışabilsin diye Blok 1'deki islemListesi burada tekrar tanımlanır)
islemListesi = [
    ["ekmek", "sut", "yumurta"],
    ["ekmek", "tereyagi"],
    ["sut", "yumurta", "peynir"],
    ["ekmek", "sut", "tereyagi", "yumurta"],
    ["peynir", "yumurta"],
    ["ekmek", "sut"],
    ["ekmek", "tereyagi", "recel"],
    ["sut", "yumurta"],
    ["ekmek", "sut", "yumurta", "peynir"],
    ["tereyagi", "recel"],
    ["ekmek", "tereyagi", "sut"],
    ["yumurta", "peynir", "sut"],
    ["ekmek", "sut", "yumurta"],
    ["ekmek", "recel"],
    ["sut", "peynir"],
    ["ekmek", "sut", "yumurta", "tereyagi"],
    ["yumurta", "sut"],
    ["ekmek", "tereyagi"],
]

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

# TransactionEncoder, değişken uzunluktaki öğe listelerini sabit sütunlu
# bir ikili (boolean) matrise dönüştürür.
urunKodlayici = TransactionEncoder()
kodlanmisDizi = urunKodlayici.fit(islemListesi).transform(islemListesi)

# Sütun adları otomatik olarak alfabetik sıradaki ürün adlarından gelir.
islemMatrisi = pd.DataFrame(kodlanmisDizi, columns=urunKodlayici.columns_)
print(islemMatrisi.shape)
# Çıktı: (18, 6)
print(islemMatrisi.head(3))
# Çıktı:
#    ekmek  peynir  recel    sut  tereyagi  yumurta
# 0   True   False  False   True     False     True
# 1   True   False  False  False      True    False
# 2  False    True  False   True     False     True