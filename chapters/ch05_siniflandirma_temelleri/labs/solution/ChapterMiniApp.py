# Dosya: ChapterMiniApp.py
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


class ChurnSiniflandiriciKarsilastirici:
    """Beş sınıflandırıcıyı aynı veri kümesinde karşılaştıran mini uygulama."""

    def __init__(self, rastgele_tohum=99):
        self.rastgele_tohum = rastgele_tohum
        self.modeller = {}
        self.cv_sonuclari = {}

    def veri_uret(self, ornek_sayisi=300):
        # Sentetik churn verisi: sozlesme_suresi, aylik_fatura, sikayet_sayisi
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

    def veriyi_bol(self):
        # Test kümesi en başta ayrılır ve seçim bitene kadar kullanılmaz
        X_egitim, X_test, y_egitim, y_test = train_test_split(
            self.oznitelik_matrisi,
            self.churn_etiketi,
            test_size=0.3,
            random_state=self.rastgele_tohum,
        )
        self.X_egitim, self.X_test = X_egitim, X_test
        self.y_egitim, self.y_test = y_egitim, y_test
        return self

    def modelleri_tanimla(self):
        # Ölçeğe duyarlı modeller ölçekleyiciyle birlikte Pipeline içinde tutulur;
        # böylece çapraz doğrulamanın her katında ölçekleyici yeniden öğrenilir
        tohum = self.rastgele_tohum
        self.modeller = {
            "karar_agaci": DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=8, random_state=tohum
            ),
            "knn": Pipeline([
                ("olcekleme", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=7)),
            ]),
            "naive_bayes": GaussianNB(),
            "lojistik_regresyon": Pipeline([
                ("olcekleme", StandardScaler()),
                ("lojistik", LogisticRegression(random_state=tohum)),
            ]),
            "svm": Pipeline([
                ("olcekleme", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=1.0, random_state=tohum)),
            ]),
        }
        return self

    def capraz_dogrula(self, kat_sayisi=5):
        # Seçim yalnızca eğitim kümesindeki çapraz doğrulama skoruna dayanır
        for model_adi, model in self.modeller.items():
            skorlar = cross_val_score(
                model, self.X_egitim, self.y_egitim, cv=kat_sayisi
            )
            self.cv_sonuclari[model_adi] = (skorlar.mean(), skorlar.std())
        return self

    def secileni_test_et(self):
        # Test kümesine yalnızca seçilen model için ve bir kez bakılır
        self.secilen_model = max(
            self.cv_sonuclari, key=lambda ad: self.cv_sonuclari[ad][0]
        )
        model = self.modeller[self.secilen_model]
        model.fit(self.X_egitim, self.y_egitim)
        self.test_dogrulugu = accuracy_score(self.y_test, model.predict(self.X_test))
        return self

    def rapor_yazdir(self):
        print("=== Churn sınıflandırıcı karşılaştırma raporu ===")
        print("5 katlı çapraz doğrulama (yalnızca eğitim kümesi):")
        for model_adi, (ortalama, sapma) in sorted(
            self.cv_sonuclari.items(), key=lambda oge: oge[1][0], reverse=True
        ):
            print(f"  {model_adi:20s}: {ortalama:.3f} ± {sapma:.3f}")
        print(f"\nSeçilen model: {self.secilen_model}")
        print(f"Test doğruluğu (tek kez): {self.test_dogrulugu:.3f}")


def main():
    # Akış: veri üret -> böl -> tanımla -> çapraz doğrula -> test et -> raporla
    uygulama = ChurnSiniflandiriciKarsilastirici(rastgele_tohum=99)
    uygulama.veri_uret(ornek_sayisi=300).veriyi_bol().modelleri_tanimla()
    uygulama.capraz_dogrula().secileni_test_et().rapor_yazdir()


if __name__ == "__main__":
    main()
