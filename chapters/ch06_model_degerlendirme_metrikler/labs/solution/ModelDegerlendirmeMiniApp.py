# File: ModelDegerlendirmeMiniApp.python
# Bölümdeki tüm kavramları birleştiren uçtan uca değerlendirme uygulaması

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)


class ChurnModelDegerlendirici:
    """Telco Churn modelini karmaşıklık matrisinden eşik optimizasyonuna kadar
    değerlendirir."""

    def __init__(self, model, esikAdaylari=None):
        self.model = model
        self.esikAdaylari = esikAdaylari or np.arange(0.2, 0.85, 0.05)
        self.sonuclar = {}

    def egitVeDegerlendir(self, xEgitim, yEgitim, xTest, yTest):
        # 1) Modeli eğit
        self.model.fit(xEgitim, yEgitim)
        olasilikTahmin = self.model.predict_proba(xTest)[:, 1]
        tahminVarsayilan = (olasilikTahmin >= 0.5).astype(int)

        # 2) Karmaşıklık matrisi ve accuracy paradoksu kontrolü
        matris = confusion_matrix(yTest, tahminVarsayilan)
        self.sonuclar["karmasiklik_matrisi"] = matris

        # 3) Kesinlik, duyarlılık, F1
        self.sonuclar["kesinlik_05"] = precision_score(yTest, tahminVarsayilan)
        self.sonuclar["duyarlilik_05"] = recall_score(yTest, tahminVarsayilan)
        self.sonuclar["f1_05"] = f1_score(yTest, tahminVarsayilan)

        # 4) ROC-AUC ve PR-AUC
        self.sonuclar["roc_auc"] = roc_auc_score(yTest, olasilikTahmin)
        self.sonuclar["pr_auc"] = average_precision_score(yTest, olasilikTahmin)

        # 5) Eşik taraması ile en iyi F1'i bul
        enIyiEsik, enIyiF1 = self._enIyiEsikBul(yTest, olasilikTahmin)
        self.sonuclar["en_iyi_esik"] = enIyiEsik
        self.sonuclar["en_iyi_f1"] = enIyiF1

        return self.sonuclar

    def _enIyiEsikBul(self, yTest, olasilikTahmin):
        enIyiEsik, enIyiF1 = 0.5, 0.0
        for esikDegeri in self.esikAdaylari:
            tahminEsikli = (olasilikTahmin >= esikDegeri).astype(int)
            f1Degeri = f1_score(yTest, tahminEsikli, zero_division=0)
            if f1Degeri > enIyiF1:
                enIyiEsik, enIyiF1 = esikDegeri, f1Degeri
        return round(enIyiEsik, 2), round(enIyiF1, 3)

    def caprazDogrula(self, xVeri, yEtiket, kSayisi=5):
        # 6) StratifiedKFold ile genellenebilirlik testi
        katlayici = StratifiedKFold(n_splits=kSayisi, shuffle=True, random_state=99)
        katSkorlari = cross_val_score(
            self.model, xVeri, yEtiket, cv=katlayici, scoring="f1"
        )
        self.sonuclar["kfold_f1_ortalama"] = round(katSkorlari.mean(), 3)
        self.sonuclar["kfold_f1_std"] = round(katSkorlari.std(), 3)
        return katSkorlari

    def raporYazdir(self):
        print("=== Churn Model Değerlendirme Raporu ===")
        print(f"Karmaşıklık Matrisi:\n{self.sonuclar['karmasiklik_matrisi']}")
        print(f"Kesinlik (eşik=0.5): {self.sonuclar['kesinlik_05']:.3f}")
        print(f"Duyarlılık (eşik=0.5): {self.sonuclar['duyarlilik_05']:.3f}")
        print(f"F1-skor (eşik=0.5): {self.sonuclar['f1_05']:.3f}")
        print(f"ROC-AUC: {self.sonuclar['roc_auc']:.3f}")
        print(f"PR-AUC: {self.sonuclar['pr_auc']:.3f}")
        print(
            f"En iyi eşik: {self.sonuclar['en_iyi_esik']} "
            f"(F1={self.sonuclar['en_iyi_f1']})"
        )
        print(
            f"K-Fold F1 ortalaması: {self.sonuclar['kfold_f1_ortalama']} "
            f"(std={self.sonuclar['kfold_f1_std']})"
        )


def main():
    # Dengesiz churn benzeri sentetik veri üretimi
    churnOzellikler, churnEtiketler = make_classification(
        n_samples=3000, n_features=12, weights=[0.86, 0.14], random_state=100
    )
    xEgitim, xTest, yEgitim, yTest = train_test_split(
        churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
        random_state=100
    )

    model = LogisticRegression(max_iter=500, class_weight="balanced")
    degerlendirici = ChurnModelDegerlendirici(model)
    degerlendirici.egitVeDegerlendir(xEgitim, yEgitim, xTest, yTest)
    degerlendirici.caprazDogrula(churnOzellikler, churnEtiketler)
    degerlendirici.raporYazdir()


if __name__ == "__main__":
    main()
# Çıktı:
# === Churn Model Değerlendirme Raporu ===
# Karmaşıklık Matrisi:
# [[603  41]
#  [ 10  96]]
# Kesinlik (eşik=0.5): 0.701
# Duyarlılık (eşik=0.5): 0.906
# F1-skor (eşik=0.5): 0.790
# ROC-AUC: 0.978
# PR-AUC: 0.918
# En iyi eşik: 0.75 (F1=0.848)
# K-Fold F1 ortalaması: 0.775 (std=0.021)