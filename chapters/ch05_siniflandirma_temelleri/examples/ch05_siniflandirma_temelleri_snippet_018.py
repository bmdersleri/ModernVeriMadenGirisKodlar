# Dogru: kategorik/sayim verisi icin CategoricalNB veya MultinomialNB tercih edilir
from sklearn.naive_bayes import CategoricalNB
model = CategoricalNB()
model.fit(oznitelik_matrisi_kategorik, [0, 1, 1, 0, 1])