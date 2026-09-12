# Doğru: güven eşiğinden geçen kurallar arasında ayrıca kaldıraç kontrolü yapılıyor
kurallar = association_rules(
    sikKumeler, metric="confidence", min_threshold=0.5, num_itemsets=18
)
anlamliKurallar = kurallar[kurallar["lift"] > 1.1]
enIyiKural = anlamliKurallar.sort_values("lift", ascending=False).iloc[0]
print(f"En iyi kural: {enIyiKural['antecedents']} -> {enIyiKural['consequents']}")