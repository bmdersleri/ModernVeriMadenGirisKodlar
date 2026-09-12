# File: ChapterMiniApp.python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score


class ChurnSiniflandiriciKarsilastirici:
    """Karar agaci, kNN ve Naive Bayes'i ayni veri kumesinde karsilastiran
    mini uygulama."""

    def __init__(self, rastgele_tohum=99):
        self.rastgele_tohum = rastgele_tohum
        self.modeller = {}
        self.sonuclar = {}

    def veri_uret(self, ornek_sayisi=300):
        # Sentetik churn veri kumesi: sozlesme_suresi, aylik_fatura, sikayet_sayisi
        np.random.seed(self.rastgele_tohum)
        sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
        aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
        sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)

        churn_etiketi = (
            (sozlesme_suresi < 12).astype(int) * 0.4
            + (sikayet_sayisi >= 3).astype(int) * 0.4
            + (aylik_fatura > 110).astype(int) * 0.2
            + np.random.normal(0, 0.1, ornek_sayisi)
        ) > 0.5
        self.churn_etiketi = churn_etiketi.astype(int)
        self.oznitelik_matrisi = np.column_stack(
            [sozlesme_suresi, aylik_fatura, sikayet_sayisi]
        ).astype(float)
        return self

    def veriyi_bol_ve_olcekle(self):
        # Egitim/test ayrimi ve kNN icin olcekleme
        X_egitim, X_test, y_egitim, y_test = train_test_split(
            self.oznitelik_matrisi,
            self.churn_etiketi,
            test_size=0.3,
            random_state=self.rastgele_tohum,
        )
        self.X_egitim, self.X_test = X_egitim, X_test
        self.y_egitim, self.y_test = y_egitim, y_test

        olcekleyici = StandardScaler()
        self.X_egitim_olcekli = olcekleyici.fit_transform(X_egitim)
        self.X_test_olcekli = olcekleyici.transform(X_test)
        return self

    def modelleri_egit(self):
        # Uc algoritmayi da egitip sonuclari sozlukte tutuyoruz
        self.modeller["karar_agaci"] = DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=8, random_state=self.rastgele_tohum
        )
        self.modeller["karar_agaci"].fit(self.X_egitim, self.y_egitim)

        self.modeller["knn"] = KNeighborsClassifier(n_neighbors=7, metric="euclidean")
        self.modeller["knn"].fit(self.X_egitim_olcekli, self.y_egitim)

        self.modeller["naive_bayes"] = GaussianNB()
        self.modeller["naive_bayes"].fit(self.X_egitim, self.y_egitim)
        return self

    def degerlendir(self):
        # Her model icin dogru veri temsiliyle test dogrulugu hesaplaniyor
        self.sonuclar["karar_agaci"] = accuracy_score(
            self.y_test, self.modeller["karar_agaci"].predict(self.X_test)
        )
        self.sonuclar["knn"] = accuracy_score(
            self.y_test, self.modeller["knn"].predict(self.X_test_olcekli)
        )
        self.sonuclar["naive_bayes"] = accuracy_score(
            self.y_test, self.modeller["naive_bayes"].predict(self.X_test)
        )
        return self.sonuclar

    def rapor_yazdir(self):
        print("=== Churn Siniflandirici Karsilastirma Raporu ===")
        for model_adi, dogruluk in sorted(
            self.sonuclar.items(), key=lambda ogeler: ogeler[1], reverse=True
        ):
            print(f"{model_adi:15s}: {dogruluk:.3f}")
        en_iyi_model = max(self.sonuclar, key=self.sonuclar.get)
        print(f"\nEn yuksek dogruluga sahip model: {en_iyi_model}")


def main():
    # Uygulamanin ana akisi: veri uret -> bol/olcekle -> egit -> degerlendir -> raporla
    uygulama = ChurnSiniflandiriciKarsilastirici(rastgele_tohum=99)
    uygulama.veri_uret(ornek_sayisi=300).veriyi_bol_ve_olcekle().modelleri_egit()
    uygulama.degerlendir()
    uygulama.rapor_yazdir()


if __name__ == "__main__":
    main()
# Çıktı: === Churn Siniflandirici Karsilastirma Raporu ===
# Çıktı: karar_agaci    : 0.789
# Çıktı: knn            : 0.789
# Çıktı: naive_bayes    : 0.744
# Çıktı:
# Çıktı: En yuksek dogruluga sahip model: karar_agaci