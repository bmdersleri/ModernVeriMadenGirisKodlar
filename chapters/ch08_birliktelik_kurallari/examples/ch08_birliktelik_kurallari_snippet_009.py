# Yanlış: kural yalnızca güvene göre "anlamlı" ilan ediliyor
kurallar = association_rules(
    sikKumeler, metric="confidence", min_threshold=0.5, num_itemsets=18
)
enIyiKural = kurallar.sort_values("confidence", ascending=False).iloc[0]
print(f"En iyi kural: {enIyiKural['antecedents']} -> {enIyiKural['consequents']}")