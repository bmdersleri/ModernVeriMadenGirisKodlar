# File: BirliktelikAnaliziHatali.python
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

islemler = [
    ["ekmek", "sut"],
    ["ekmek", "yumurta"],
    ["sut", "yumurta"],
]

kodlayici = TransactionEncoder()
matris = kodlayici.fit_transform(islemler)  # Hata 1

sikKumeler = apriori(matris, min_support=1.5)  # Hata 2

kurallar = association_rules(sikKumeler, metric="confidence")  # Hata 3

for satir in kurallar:  # Hata 4
    print(satir["antecedents"], "->", satir["consequents"])

destek = kurallar["support"] / kurallar["confidence"]  # Hata 5
print(f"Ters oran: {destek}")

enGuvenilirKural = kurallar.sort_values("confidence", ascending=True).iloc[0]  # Hata 6
print(f"En güvenilir kural: {enGuvenilirKural}")