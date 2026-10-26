# Parça: yalnızca model tanımı.
# Doğru: varsayılan Laplace düzeltmesi (alpha=1.0) korunmalı veya açıkça ayarlanmalı
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB(alpha=1.0)