# market_basket_onehot.py — Blok 2: One-hot işlem-öğe matrisine dönüştürme
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

# Blok 1'deki 18 fişlik liste, aynı klasördeki dosyadan içe aktarılır.
from market_basket_islem_verisi import islemListesi

# TransactionEncoder, değişken uzunluktaki öğe listelerini sabit sütunlu
# bir ikili (boolean) matrise dönüştürür.
urunKodlayici = TransactionEncoder()
kodlanmisDizi = urunKodlayici.fit(islemListesi).transform(islemListesi)

# Sütun adları otomatik olarak alfabetik sıradaki ürün adlarından gelir.
islemMatrisi = pd.DataFrame(kodlanmisDizi, columns=urunKodlayici.columns_)

if __name__ == "__main__":
    print(islemMatrisi.shape)
    # Çıktı: (18, 6)
    print(islemMatrisi.head(3))
    # Çıktı:
    #    ekmek  peynir  recel    sut  tereyagi  yumurta
    # 0   True   False  False   True     False     True
    # 1   True   False  False  False      True    False
    # 2  False    True  False   True     False     True