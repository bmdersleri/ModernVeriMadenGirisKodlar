# Parça — Doğru: güven eşiğini geçen kurallar ayrıca lift ile süzülüyor
kurallar = association_rules(sikKumeler, metric="confidence", min_threshold=0.5)
anlamliKurallar = kurallar[kurallar["lift"] > 1.1]
enIyiKural = anlamliKurallar.sort_values("lift", ascending=False).iloc[0]
print(f"En iyi kural: {enIyiKural['antecedents']} -> {enIyiKural['consequents']}")
