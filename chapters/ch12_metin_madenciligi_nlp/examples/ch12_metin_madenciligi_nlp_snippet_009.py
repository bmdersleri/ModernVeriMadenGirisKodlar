from sklearn.feature_extraction.text import TfidfVectorizer

# Hatalı: Her belge ayrı sözlükle vektörleştirilir.
# Böylece sütunların anlamı aynı değildir.
# Bu iki vektör karşılaştırılamaz.
ilk_vektor = TfidfVectorizer().fit_transform(["internet yavaş"])
ikinci_vektor = TfidfVectorizer().fit_transform(["internet kopuyor"])