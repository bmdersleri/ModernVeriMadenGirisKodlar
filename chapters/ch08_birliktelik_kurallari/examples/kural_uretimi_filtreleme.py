# kural_uretimi_filtreleme.py — Blok 6: Kural üretimi ve lift'e göre filtreleme
from mlxtend.frequent_patterns import association_rules, fpgrowth

from market_basket_onehot import islemMatrisi

sikKumeler = fpgrowth(islemMatrisi, min_support=0.2, use_colnames=True)

# min_threshold, metric parametresine göre yorumlanır; burada güven eşiği.
kurallar = association_rules(sikKumeler, metric="confidence", min_threshold=0.5)
print(f"Toplam üretilen kural sayısı: {len(kurallar)}")

# Yalnızca bağımsızlıktan belirgin biçimde sapan (lift'i 1'in belirgin
# üzerinde olan) kuralları tut; eşit lift'te güveni yüksek olan önce gelir.
anlamliKurallar = kurallar[kurallar["lift"] > 1.1].sort_values(
    ["lift", "confidence"], ascending=False
)
print(f"lift > 1.1 olan kural sayısı: {len(anlamliKurallar)}")

# frozenset sütunlarını okunaklı ve kararlı bir metne çeviriyoruz.
tablo = anlamliKurallar[["support", "confidence", "lift"]].round(3)
tablo.insert(0, "sonuc", anlamliKurallar["consequents"].map(sorted).map(", ".join))
tablo.insert(0, "oncul", anlamliKurallar["antecedents"].map(sorted).map(", ".join))
print(tablo.head(5).to_string(index=False))
# Çıktı:
# Toplam üretilen kural sayısı: 13
# lift > 1.1 olan kural sayısı: 9
#          oncul    sonuc  support  confidence  lift
# ekmek, yumurta      sut    0.278       1.000 1.500
#         peynir  yumurta    0.222       0.800 1.440
#       tereyagi    ekmek    0.333       0.857 1.403
#          ekmek tereyagi    0.333       0.545 1.403
#        yumurta      sut    0.500       0.900 1.350