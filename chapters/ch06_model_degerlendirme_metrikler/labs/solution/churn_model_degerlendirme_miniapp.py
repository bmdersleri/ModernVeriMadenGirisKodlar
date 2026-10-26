# ModelDegerlendirmeMiniApp.py
# Bölümdeki tüm kavramları birleştiren uçtan uca değerlendirme uygulaması

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)


class ChurnModelDegerlendirici:
    """Churn modelini karmaşıklık matrisinden eşik seçimine kadar değerlendirir.

    Eşik doğrulama kümesinde seçilir; dış test yalnız son raporda kullanılır.
    """

    def __init__(self, model, esikAdaylari=None):
        self.model = model
        if esikAdaylari is None:
            esikAdaylari = np.round(np.arange(0.05, 1.0, 0.05), 2)
        self.esikAdaylari = esikAdaylari
        self.esik = 0.5
        self.sonuclar = {}

    def egitVeDegerlendir(self, xEgitim, yEgitim, xDogrulama, yDogrulama):
        # 1) Modeli yalnız eğitim kümesinde eğit
        self.model.fit(xEgitim, yEgitim)
        olasilik = self.model.predict_proba(xDogrulama)[:, 1]
        tahmin = (olasilik >= 0.5).astype(int)

        # 2) Doğrulamada karmaşıklık matrisi, kesinlik, duyarlılık, F1 (eşik 0.5)
        self.sonuclar["karmasiklik_matrisi"] = confusion_matrix(yDogrulama, tahmin)
        self.sonuclar["kesinlik_05"] = precision_score(yDogrulama, tahmin)
        self.sonuclar["duyarlilik_05"] = recall_score(yDogrulama, tahmin)
        self.sonuclar["f1_05"] = f1_score(yDogrulama, tahmin)

        # 3) Eşikten bağımsız özetler: ROC-AUC ve ortalama kesinlik (AP)
        self.sonuclar["roc_auc"] = roc_auc_score(yDogrulama, olasilik)
        self.sonuclar["ap"] = average_precision_score(yDogrulama, olasilik)

        # 4) Eşik taraması doğrulama skorlarıyla yapılır, sonra dondurulur
        self.esik, self.sonuclar["dogrulama_f1"] = self._enIyiEsikBul(
            yDogrulama, olasilik
        )
        return self.sonuclar

    def _enIyiEsikBul(self, yGercek, olasilik):
        enIyiEsik, enIyiF1 = 0.5, 0.0
        for esikDegeri in self.esikAdaylari:
            tahminEsikli = (olasilik >= esikDegeri).astype(int)
            f1Degeri = f1_score(yGercek, tahminEsikli, zero_division=0)
            if f1Degeri > enIyiF1:
                enIyiEsik, enIyiF1 = esikDegeri, f1Degeri
        return float(enIyiEsik), enIyiF1

    def caprazDogrula(self, xGelistirme, yGelistirme, kSayisi=5):
        # 5) StratifiedKFold yalnız geliştirme verisinde; dış test katlara girmez
        katlayici = StratifiedKFold(n_splits=kSayisi, shuffle=True, random_state=42)
        katSkorlari = cross_val_score(
            self.model, xGelistirme, yGelistirme, cv=katlayici, scoring="f1"
        )
        self.sonuclar["kfold_f1_ortalama"] = round(katSkorlari.mean(), 3)
        self.sonuclar["kfold_f1_std"] = round(katSkorlari.std(), 3)
        return katSkorlari

    def testRaporu(self, xTest, yTest):
        # 6) Dondurulmuş eşikle dış test: yalnız bir kez
        olasilik = self.model.predict_proba(xTest)[:, 1]
        tahmin = (olasilik >= self.esik).astype(int)
        self.sonuclar["test_f1"] = f1_score(yTest, tahmin)
        self.sonuclar["test_duyarlilik"] = recall_score(yTest, tahmin)

    def raporYazdir(self):
        s = self.sonuclar
        print("=== Churn Model Değerlendirme Raporu ===")
        print("Doğrulama karmaşıklık matrisi (eşik=0.5):")
        print(s["karmasiklik_matrisi"])
        print(f"Kesinlik (eşik=0.5): {s['kesinlik_05']:.3f}")
        print(f"Duyarlılık (eşik=0.5): {s['duyarlilik_05']:.3f}")
        print(f"F1-skor (eşik=0.5): {s['f1_05']:.3f}")
        print(f"ROC-AUC: {s['roc_auc']:.3f}")
        print(f"Ortalama kesinlik (AP): {s['ap']:.3f}")
        print(f"Doğrulamada seçilen eşik: {self.esik} (F1={s['dogrulama_f1']:.3f})")
        print(
            f"K-Fold F1 ortalaması: {s['kfold_f1_ortalama']} "
            f"(std={s['kfold_f1_std']})"
        )
        print(
            f"Dış test (eşik={self.esik}): F1={s['test_f1']:.3f}, "
            f"duyarlılık={s['test_duyarlilik']:.3f}"
        )


def main():
    # Dengesiz churn benzeri sentetik veri üretimi
    churnOzellikler, churnEtiketler = make_classification(
        n_samples=3000, n_features=12, weights=[0.86, 0.14], random_state=100
    )
    # Önce dış test ayrılır; geliştirme verisi eğitim/doğrulamaya bölünür
    xGelistirme, xTest, yGelistirme, yTest = train_test_split(
        churnOzellikler, churnEtiketler, test_size=0.2, stratify=churnEtiketler,
        random_state=100
    )
    xEgitim, xDogrulama, yEgitim, yDogrulama = train_test_split(
        xGelistirme, yGelistirme, test_size=0.25, stratify=yGelistirme,
        random_state=100
    )

    model = LogisticRegression(max_iter=500, class_weight="balanced")
    degerlendirici = ChurnModelDegerlendirici(model)
    degerlendirici.egitVeDegerlendir(xEgitim, yEgitim, xDogrulama, yDogrulama)
    degerlendirici.caprazDogrula(xGelistirme, yGelistirme)
    degerlendirici.testRaporu(xTest, yTest)
    degerlendirici.raporYazdir()


if __name__ == "__main__":
    main()
# Çıktı:
# === Churn Model Değerlendirme Raporu ===
# Doğrulama karmaşıklık matrisi (eşik=0.5):
# [[473  43]
#  [  7  77]]
# Kesinlik (eşik=0.5): 0.642
# Duyarlılık (eşik=0.5): 0.917
# F1-skor (eşik=0.5): 0.755
# ROC-AUC: 0.973
# Ortalama kesinlik (AP): 0.905
# Doğrulamada seçilen eşik: 0.9 (F1=0.850)
# K-Fold F1 ortalaması: 0.777 (std=0.017)
# Dış test (eşik=0.9): F1=0.844, duyarlılık=0.765