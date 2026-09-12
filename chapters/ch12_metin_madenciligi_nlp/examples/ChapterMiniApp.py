# File: ChapterMiniApp.python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

class MusteriYorumuAnalizcisi:
    # Sınıf, eğitim verisini ve tahmin boru hattını bir arada tutar.
    # Basit örnek üretim ölçeğinde veri yönetişimi yerine geçmez.
    # Her yeni yorum aynı dönüşüm zincirinden geçirilir.
    def __init__(self) -> None:
        self.egitim_yorumlari = [
            "internet hızlı destek ilgili",
            "fatura yüksek bağlantı sürekli kopuyor",
            "uygulama kullanışlı hizmet iyi",
            "müşteri hizmetleri sorunu çözmedi",
        ]
        self.etiketler = [1, 0, 1, 0]
        self.boru_hatti = Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("siniflandirici", LogisticRegression(max_iter=1000)),
            ]
        )

    def egit(self) -> None:
        # Eğitim, TF-IDF sözlüğünü ve sınıflandırıcı ağırlıklarını öğrenir.
        # Bu metod yeni tahminlerden önce çağrılmalıdır.
        # Küçük veri kümesi yalnızca örnek içindir.
        self.boru_hatti.fit(self.egitim_yorumlari, self.etiketler)

    def analiz_et(self, yeni_yorum: str) -> None:
        # Boş girdiler model yerine kullanıcıya açıklayıcı hata verir.
        # Tahmin, 1 olumlu ve 0 olumsuz olarak yorumlanır.
        # Benzerlik eğitim yorumlarıyla karşılaştırılır.
        if not yeni_yorum.strip():
            print("Uyarı: Boş yorum analiz edilemez.")
            return

        tahmin = self.boru_hatti.predict([yeni_yorum])[0]
        duygu = "olumlu" if tahmin == 1 else "olumsuz"

        vektorlestirici = self.boru_hatti.named_steps["tfidf"]
        egitim_matrisi = vektorlestirici.transform(self.egitim_yorumlari)
        yeni_vektor = vektorlestirici.transform([yeni_yorum])
        skorlar = cosine_similarity(yeni_vektor, egitim_matrisi).flatten()

        en_benzer_indeks = skorlar.argmax()
        print(f"Duygu tahmini: {duygu}")
        print(f"En benzer yorum: {self.egitim_yorumlari[en_benzer_indeks]}")
        print(f"Benzerlik skoru: {skorlar[en_benzer_indeks]:.2f}")
        # Çıktı: Duygu tahmini, benzer eğitim yorumu ve skor gösterilir.

if __name__ == "__main__":
    # Ana akış sınıfı oluşturur, eğitir ve yeni yorumu analiz eder.
    # Bu yapı test edilebilir ve genişletilebilir bir başlangıç sunar.
    # Gerçek projede veriler güvenli bir kaynaktan okunmalıdır.
    analizci = MusteriYorumuAnalizcisi()
    analizci.egit()
    analizci.analiz_et("internet yavaş ve destek ekibi sorunu çözmedi")