from sklearn.feature_extraction.text import TfidfVectorizer

# Doğru: Tek vektörleştirici ortak sözlük kurar.
# Her satır aynı sütun uzayında temsil edilir.
# Kosinüs karşılaştırması artık anlamlıdır.
ortak_vektorlestirici = TfidfVectorizer()
ortak_matrisi = ortak_vektorlestirici.fit_transform(
    ["internet yavaş", "internet kopuyor"]
)