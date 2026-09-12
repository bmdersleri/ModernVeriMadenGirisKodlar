# Yanlis: MultinomialNB'de alpha=0 kullanmak, egitimde hic gorulmemis bir
# kelime/kategori geldiginde olasiligi tamamen sifirlar ve tum sonsal
# olasiligi sifira indirir
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB(alpha=0)