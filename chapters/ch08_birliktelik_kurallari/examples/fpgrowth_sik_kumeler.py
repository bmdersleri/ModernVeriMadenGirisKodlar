# market_basket_analiz.py — Blok 5: FP-Growth ile sık öğe kümesi çıkarımı
# (Bolumun bagimsiz calisabilmesi icin islemMatrisi ve sikKumelerApriori burada
# tekrar olusturulur)
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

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

urunKodlayici = TransactionEncoder()
kodlanmisDizi = urunKodlayici.fit(islemListesi).transform(islemListesi)
islemMatrisi = pd.DataFrame(kodlanmisDizi, columns=urunKodlayici.columns_)
from mlxtend.frequent_patterns import apriori
sikKumelerApriori = apriori(islemMatrisi, min_support=0.3, use_colnames=True)

from mlxtend.frequent_patterns import fpgrowth

sikKumelerFpGrowth = fpgrowth(islemMatrisi, min_support=0.3, use_colnames=True)

# Aynı eşikte Apriori ve FP-Growth aynı öğe kümesi sayısını üretmeli;
# aralarındaki fark yalnızca hesaplama yöntemidir, sonuç kümesi değil.
print(f"Apriori küme sayısı: {len(sikKumelerApriori)}")
print(f"FP-Growth küme sayısı: {len(sikKumelerFpGrowth)}")
# Çıktı:
# Apriori küme sayısı: 7
# FP-Growth küme sayısı: 7

aprioriKumeleri = set(frozenset(k) for k in sikKumelerApriori["itemsets"])
fpGrowthKumeleri = set(frozenset(k) for k in sikKumelerFpGrowth["itemsets"])
print(f"İki yöntem aynı kümeleri mi buldu? {aprioriKumeleri == fpGrowthKumeleri}")
# Çıktı: İki yöntem aynı kümeleri mi buldu? True