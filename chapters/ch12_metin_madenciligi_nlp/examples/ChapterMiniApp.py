# File: ChapterMiniApp.py
import numpy as np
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

    def analiz_et(self, yeni_yorum: str, kararsizlik_payi: float = 0.05) -> None:
        # Boş girdiler model yerine kullanıcıya açıklayıcı uyarı verir.
        # p(olumlu) 0.5'e kararsızlık payından yakınsa karar verilmez.
        # Eşit benzerlik skorlu eğitim yorumlarının hepsi raporlanır.
        if not yeni_yorum.strip():
            print("Uyarı: Boş yorum analiz edilemez.")
            return

        p_olumlu = self.boru_hatti.predict_proba([yeni_yorum])[0, 1]
        if abs(p_olumlu - 0.5) < kararsizlik_payi:
            duygu = "kararsız (insan incelemesi gerekli)"
        else:
            duygu = "olumlu" if p_olumlu > 0.5 else "olumsuz"

        vektorlestirici = self.boru_hatti.named_steps["tfidf"]
        egitim_matrisi = vektorlestirici.transform(self.egitim_yorumlari)
        yeni_vektor = vektorlestirici.transform([yeni_yorum])
        skorlar = cosine_similarity(yeni_vektor, egitim_matrisi).flatten()
        en_yuksek = skorlar.max()

        print(f"Yorum: {yeni_yorum}")
        print(f"Duygu tahmini: {duygu}, p(olumlu) = {p_olumlu:.3f}")
        print(f"En yüksek benzerlik: {en_yuksek:.2f}")
        for indeks in np.flatnonzero(np.isclose(skorlar, en_yuksek)):
            etiket = "olumlu" if self.etiketler[indeks] == 1 else "olumsuz"
            print(f"  - {self.egitim_yorumlari[indeks]} ({etiket})")

if __name__ == "__main__":
    # Ana akış sınıfı oluşturur, eğitir ve iki yeni yorumu analiz eder.
    # Gerçek projede veriler güvenli bir kaynaktan okunmalıdır.
    analizci = MusteriYorumuAnalizcisi()
    analizci.egit()
    analizci.analiz_et("internet yavaş ve destek ekibi sorunu çözmedi")
    analizci.analiz_et("fatura yüksek ve bağlantı sürekli kopuyor")