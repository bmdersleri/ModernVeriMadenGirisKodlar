import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Metinler önceki örneklerdeki temizleme mantığıyla uyumludur.
# CountVectorizer ham sıklığı, TfidfVectorizer ağırlığı gösterir.
# Aynı belge sırası iki tabloda da korunur.
temiz_yorumlar = [
    "internet yavaş destek yetersiz",
    "fatura yüksek destek iyi",
    "internet hızlı bağlantı iyi",
]

sayim_vektorlestirici = CountVectorizer()
tfidf_vektorlestirici = TfidfVectorizer()

sayim_matrisi = sayim_vektorlestirici.fit_transform(temiz_yorumlar)
tfidf_matrisi = tfidf_vektorlestirici.fit_transform(temiz_yorumlar)

sayim_tablosu = pd.DataFrame(
    sayim_matrisi.toarray(),
    columns=sayim_vektorlestirici.get_feature_names_out(),
)
tfidf_tablosu = pd.DataFrame(
    tfidf_matrisi.toarray().round(2),
    columns=tfidf_vektorlestirici.get_feature_names_out(),
)

print("Bag-of-Words:")
print(sayim_tablosu)
print("\nTF-IDF:")
print(tfidf_tablosu)
# Çıktı: Bag-of-Words tablosunda tekrar sayıları görünür.
# Çıktı: TF-IDF tablosunda ayırt edici terimler daha yüksek ağırlık alır.