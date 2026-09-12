# market_basket_analiz.py — Blok 6: Kural üretimi ve kaldırağa göre filtreleme
# (Bolumun bagimsiz calisabilmesi icin islemMatrisi burada tekrar olusturulur)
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

from mlxtend.frequent_patterns import association_rules, fpgrowth

sikKumeler = fpgrowth(islemMatrisi, min_support=0.2, use_colnames=True)

# min_threshold, metric parametresine göre yorumlanır; burada güven eşiği.
kurallar = association_rules(
    sikKumeler, metric="confidence", min_threshold=0.5, num_itemsets=len(islemListesi)
)
print(f"Toplam üretilen kural sayısı: {len(kurallar)}")
# Çıktı: Toplam üretilen kural sayısı: 13

# Yalnızca gerçekten anlamlı (kaldıracı 1'in belirgin üzerinde) kuralları tut.
anlamliKurallar = kurallar[kurallar["lift"] > 1.1].sort_values(
    "lift", ascending=False
)
print(
    anlamliKurallar[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].head(5)
)
# Çıktı (kaldırağa göre azalan sırada ilk 5 kural, sütunlar kısaltılmış):
#                   antecedents            consequents  ...  confidence      lift
#   frozenset({yumurta, ekmek})       frozenset({sut})  ...    1.000000  1.500000
#           frozenset({peynir})   frozenset({yumurta})  ...    0.800000  1.440000
#            frozenset({ekmek})  frozenset({tereyagi})  ...    0.545455  1.402597
#        frozenset({tereyagi})     frozenset({ekmek})  ...    0.857143  1.402597
#          frozenset({yumurta})       frozenset({sut})  ...    0.900000  1.350000