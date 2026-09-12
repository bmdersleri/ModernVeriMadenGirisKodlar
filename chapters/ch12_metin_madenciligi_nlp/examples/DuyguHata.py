# File: DuyguHata.python
from sklearn.feature_extraction.text import TfidfVectorizer

# Hata: Metinler liste yerine tek bir karakter dizisidir.
# Hata: Stop-word kümesi yanlış türde kullanılmıştır.
# Hata: Vektörleştirici boş metinle eğitilmektedir.
yorumlar = "internet kötü", "destek iyi"
durak_kelimeler = ["ve", "ile"]
vektorlestirici = TfidfVectorizer(stop_words=durak_kelimeler)
matris = vektorlestirici.fit_transform("")
print(matris[2])
# Çıktı: Kod hata üretir.