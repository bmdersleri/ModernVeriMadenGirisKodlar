# Parça: yalnızca model tanımı.
# Yanlış: MultinomialNB'de alpha=0 kullanmak; bir sınıfta eğitimde hiç
# görülmemiş bir kelime, o sınıfın sonsal olasılığını sıfıra indirir
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB(alpha=0)