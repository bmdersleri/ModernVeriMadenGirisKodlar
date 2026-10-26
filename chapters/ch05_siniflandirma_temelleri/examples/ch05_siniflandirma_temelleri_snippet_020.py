# Parça: bir önceki kodun oznitelik_matrisi_kategorik değişkenini kullanır.
# Doğru: kategorik veri için CategoricalNB, sayım verisi için MultinomialNB
from sklearn.naive_bayes import CategoricalNB
model = CategoricalNB()
model.fit(oznitelik_matrisi_kategorik, [0, 1, 1, 0, 1])