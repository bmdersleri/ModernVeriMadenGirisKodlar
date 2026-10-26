# Dosya: EnsembleMiniApp.py
# Bu uygulama, bölümde işlenen tüm kavramları (bootstrap, bagging,
# Random Forest, OOB, öznitelik önemi) tek bir akışta birleştirir.

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score


class TopluluklaChurnAnalizi:
    """Bagging ve Random Forest'ı tek bir churn benzeri veri seti üzerinde
    karşılaştırıp OOB skoru ve öznitelik önemini raporlayan mini uygulama."""

    def __init__(self, rastgeleTohum=17):
        self.rastgeleTohum = rastgeleTohum
        self.oznitelikIsimleri = [
            "musteriSuresi_ay", "aylikUcret", "toplamUcret", "sozlesmeTipi",
            "destekCagriSayisi", "faturaOdemeGecikmesi", "internetHizi",
            "hizmetSayisi", "otomatikOdeme", "yasGrubu"
        ]
        self._veriHazirla()

    def _veriHazirla(self):
        # Sentetik, dengesiz churn benzeri veri üretimi
        ozellikler, etiketler = make_classification(
            n_samples=700, n_features=len(self.oznitelikIsimleri),
            n_informative=6, n_redundant=2, weights=[0.7, 0.3],
            random_state=self.rastgeleTohum
        )
        self.egitimX, self.testX, self.egitimY, self.testY = train_test_split(
            ozellikler, etiketler, test_size=0.3,
            random_state=self.rastgeleTohum, stratify=etiketler
        )

    def bootstrap_ornegi_goster(self):
        # Bootstrap: tek bir çekilişte OOB gözlem sayısı
        rng = np.random.default_rng(self.rastgeleTohum)
        gozlemIndeksleri = np.arange(len(self.egitimX))
        bootstrapIndeks = rng.choice(
            gozlemIndeksleri, size=len(gozlemIndeksleri), replace=True
        )
        oobIndeks = set(gozlemIndeksleri) - set(bootstrapIndeks)
        print(f"[Bootstrap] Eğitim seti boyutu: {len(gozlemIndeksleri)}, "
              f"OOB gözlem sayısı: {len(oobIndeks)} "
              f"(~%{len(oobIndeks)/len(gozlemIndeksleri)*100:.1f})")

    def bagging_vs_tek_agac(self):
        # Bagging: tek ağaç ile 60 ağaçlık oylamanın test doğruluğu
        tekAgac = DecisionTreeClassifier(random_state=self.rastgeleTohum)
        tekAgac.fit(self.egitimX, self.egitimY)
        tekAgacDogruluk = accuracy_score(self.testY, tekAgac.predict(self.testX))

        baggingModeli = BaggingClassifier(
            estimator=DecisionTreeClassifier(), n_estimators=60,
            random_state=self.rastgeleTohum
        )
        baggingModeli.fit(self.egitimX, self.egitimY)
        baggingDogruluk = accuracy_score(self.testY, baggingModeli.predict(self.testX))

        print(
            f"[Bagging] Tek ağaç: {tekAgacDogruluk:.3f}  |  "
            f"Bagging(60): {baggingDogruluk:.3f}"
        )

    def random_forest_egit_ve_dogrula(self):
        # Random Forest: test doğruluğu ve OOB skoru
        self.ormanModeli = RandomForestClassifier(
            n_estimators=250, max_features="sqrt", oob_score=True,
            random_state=self.rastgeleTohum, n_jobs=-1
        )
        self.ormanModeli.fit(self.egitimX, self.egitimY)
        testDogruluk = self.ormanModeli.score(self.testX, self.testY)
        print(f"[Random Forest] Test doğruluğu: {testDogruluk:.3f}  |  "
              f"OOB skoru: {self.ormanModeli.oob_score_:.3f}")

    def oznitelik_onemi_raporla(self, ilkKac=5):
        # Öznitelik önemi: MDI sıralamasının ilk değişkenleri
        onemSkorlari = pd.Series(
            self.ormanModeli.feature_importances_, index=self.oznitelikIsimleri
        ).sort_values(ascending=False)
        print(f"[Öznitelik Önemi] İlk {ilkKac} değişken:")
        print(onemSkorlari.head(ilkKac).round(3))


def main():
    analiz = TopluluklaChurnAnalizi(rastgeleTohum=17)
    analiz.bootstrap_ornegi_goster()
    analiz.bagging_vs_tek_agac()
    analiz.random_forest_egit_ve_dogrula()
    analiz.oznitelik_onemi_raporla(ilkKac=5)


if __name__ == "__main__":
    main()

# Çıktı:
# [Bootstrap] Eğitim seti boyutu: 490, OOB gözlem sayısı: 172 (~%35.1)
# [Bagging] Tek ağaç: 0.886  |  Bagging(60): 0.900
# [Random Forest] Test doğruluğu: 0.914  |  OOB skoru: 0.927
# [Öznitelik Önemi] İlk 5 değişken:
# aylikUcret          0.319
# yasGrubu            0.112
# musteriSuresi_ay    0.108
# internetHizi        0.102
# otomatikOdeme       0.093
# dtype: float64