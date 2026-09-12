from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# İlk yorum arama sorgusu gibi düşünülür.
# Diğer yorumlar benzer şikâyetleri bulmak için karşılaştırılır.
# Skorlar büyükten küçüğe sıralanacaktır.
yorumlar = [
    "internet bağlantısı sürekli kopuyor",
    "bağlantı kesiliyor internet çok yavaş",
    "fatura tutarım beklediğimden yüksek",
]

vektorlestirici = TfidfVectorizer()
tfidf_matrisi = vektorlestirici.fit_transform(yorumlar)
benzerlik_skorlari = cosine_similarity(tfidf_matrisi[0:1], tfidf_matrisi).flatten()

sirali_sonuclar = sorted(
    enumerate(benzerlik_skorlari),
    key=lambda sonuc: sonuc[1],
    reverse=True,
)

for yorum_indeksi, benzerlik_skoru in sirali_sonuclar:
    print(f"{benzerlik_skoru:.2f} -> {yorumlar[yorum_indeksi]}")
# Çıktı: 1.00 -> internet bağlantısı sürekli kopuyor
# Çıktı: Yaklaşık 0.14 -> bağlantı kesiliyor internet çok yavaş
# Çıktı: 0.00 -> fatura tutarım beklediğimden yüksek