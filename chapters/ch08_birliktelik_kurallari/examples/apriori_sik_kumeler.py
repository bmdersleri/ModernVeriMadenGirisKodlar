# apriori_sik_kumeler.py — Blok 4: Apriori ile sık öğe kümesi çıkarımı
from mlxtend.frequent_patterns import apriori

# Blok 2'deki one-hot matris, aynı klasördeki dosyadan içe aktarılır.
from market_basket_onehot import islemMatrisi

# min_support düşürüldükçe daha fazla öğe kümesi eşiği geçer (sık olur).
for esikDegeri in (0.5, 0.3, 0.15):
    sikKumelerApriori = apriori(
        islemMatrisi, min_support=esikDegeri, use_colnames=True
    )
    print(f"min_support={esikDegeri} -> {len(sikKumelerApriori)} sık öğe kümesi")
# Çıktı:
# min_support=0.5 -> 4 sık öğe kümesi
# min_support=0.3 -> 7 sık öğe kümesi
# min_support=0.15 -> 16 sık öğe kümesi

sikKumelerApriori = apriori(islemMatrisi, min_support=0.3, use_colnames=True)
# frozenset içindeki öğelerin yazdırılma sırası çalıştırmadan çalıştırmaya
# değişebilir; kararlı çıktı için öğeleri alfabetik bir metne çeviriyoruz.
gosterim = sikKumelerApriori.assign(
    itemsets=sikKumelerApriori["itemsets"].map(sorted).map(", ".join)
)
print(gosterim.sort_values("support", ascending=False).head(5).round(3))
# Çıktı (destek azalan sırada ilk 5 satır):
#    support      itemsets
# 1    0.667           sut
# 0    0.611         ekmek
# 3    0.556       yumurta
# 6    0.500  sut, yumurta
# 2    0.389      tereyagi