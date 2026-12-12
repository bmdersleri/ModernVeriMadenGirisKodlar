# File: BirliktelikAnaliziDuzeltilmis.py
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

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
    sikKumeler, metric="confidence", min_threshold=0.3
)  # Düzeltme 3

satirlar = []
for _, satir in kurallar.iterrows():  # Düzeltme 4
    oncul = ", ".join(sorted(satir["antecedents"]))
    sonuc = ", ".join(sorted(satir["consequents"]))
    satirlar.append(f"{oncul} -> {sonuc} (güven={satir['confidence']:.3f})")
# Kural sırası çalıştırmadan çalıştırmaya değişebildiği için alfabetik yazılır.
for metin in sorted(satirlar):
    print(metin)

# Düzeltme 5: support / confidence = destek(X); mlxtend bunu zaten
# "antecedent support" sütununda verir, ayrı bir "ters oran" hesaplanmaz.

siraliKurallar = kurallar.sort_values("confidence", ascending=False)  # Düzeltme 6
enYuksekGuven = siraliKurallar["confidence"].iloc[0]
esitSayisi = (kurallar["confidence"] == enYuksekGuven).sum()
print(f"En yüksek güven: {enYuksekGuven:.3f} ({esitSayisi} kural bu değerde)")