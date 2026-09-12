# File: DuyguDuzeltildi.python
from sklearn.feature_extraction.text import TfidfVectorizer

# Metinler açık bir liste içinde tutulur.
# Vektörleştirici yalnızca anlamlı belge koleksiyonunda eğitilir.
# Matris satırları geçerli indekslerle okunur.
yorumlar = ["internet kötü", "destek iyi"]
durak_kelimeler = {"ve", "ile"}

vektorlestirici = TfidfVectorizer(stop_words=list(durak_kelimeler))
matris = vektorlestirici.fit_transform(yorumlar)

print(matris[0].toarray())
# Çıktı: İlk yorumun TF-IDF vektörü yazdırılır.