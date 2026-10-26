# File: DuyguHata.py
from sklearn.feature_extraction.text import TfidfVectorizer

yorumlar = "internet kötü", "destek iyi"
durak_kelimeler = ["ve", "ile"]
vektorlestirici = TfidfVectorizer(stop_words=durak_kelimeler)
matris = vektorlestirici.fit_transform("")
print(matris[2])
# Çıktı: ValueError: Iterable over raw text documents expected, string object received.