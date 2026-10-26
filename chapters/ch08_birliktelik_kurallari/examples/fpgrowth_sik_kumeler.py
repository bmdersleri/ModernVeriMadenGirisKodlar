# fpgrowth_sik_kumeler.py — Blok 5: FP-Growth ile sık öğe kümesi çıkarımı
from mlxtend.frequent_patterns import apriori, fpgrowth

from market_basket_onehot import islemMatrisi

sikKumelerApriori = apriori(islemMatrisi, min_support=0.3, use_colnames=True)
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