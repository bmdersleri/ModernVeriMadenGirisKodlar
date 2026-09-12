# File: BirliktelikAnaliziDuzeltilmis.python
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

islemler = [
    ["ekmek", "sut"],
    ["ekmek", "yumurta"],
    ["sut", "yumurta"],
]

kodlayici = TransactionEncoder()
kodlanmisDizi = kodlayici.fit(islemler).transform(islemler)
matris = pd.DataFrame(kodlanmisDizi, columns=kodlayici.columns_)  # Düzeltme 1

sikKumeler = apriori(matris, min_support=0.3, use_colnames=True)  # Düzeltme 2

kurallar = association_rules(
    sikKumeler, metric="confidence", min_threshold=0.3, num_itemsets=len(islemler)
)  # Düzeltme 3

for _, satir in kurallar.iterrows():  # Düzeltme 4
    print(satir["antecedents"], "->", satir["consequents"])

enGuvenilirKural = kurallar.sort_values("confidence", ascending=False).iloc[0]
# Düzeltme 6
print(
    f"En güvenilir kural: {enGuvenilirKural['antecedents']} -> "
    f"{enGuvenilirKural['consequents']}"
)