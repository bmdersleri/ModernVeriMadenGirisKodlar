# market_basket_analiz.py — Blok 4: Apriori ile sık öğe kümesi çıkarımı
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

from mlxtend.frequent_patterns import apriori

# min_support düşürüldükçe daha fazla aday öğe kümesi hayatta kalır.
for esikDegeri in (0.5, 0.3, 0.15):
    sikKumelerApriori = apriori(
        islemMatrisi, min_support=esikDegeri, use_colnames=True
    )
    print(
        f"min_support={esikDegeri} -> {len(sikKumelerApriori)} aday öğe kümesi"
    )
# Çıktı:
# min_support=0.5 -> 4 aday öğe kümesi
# min_support=0.3 -> 7 aday öğe kümesi
# min_support=0.15 -> 16 aday öğe kümesi

sikKumelerApriori = apriori(islemMatrisi, min_support=0.3, use_colnames=True)
print(sikKumelerApriori.sort_values("support", ascending=False).head(5))
# Çıktı (destek azalan sırada ilk 5 satır):
#     support                   itemsets
# ...   0.667           frozenset({sut})
# ...   0.611         frozenset({ekmek})
# ...   0.556       frozenset({yumurta})
# ...   0.500  frozenset({yumurta, sut})
# ...   0.389      frozenset({tereyagi})