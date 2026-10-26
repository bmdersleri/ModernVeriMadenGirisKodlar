# roc_pr_egrileri.py
# ROC ve PR eğrilerini yan yana çizerek aynı model
# için iki farklı hikâyeyi karşılaştırma

import matplotlib
matplotlib.use("Agg")  # pencere açmadan PNG dosyasına çizer
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)

# Ağır dengesiz churn benzeri veri (%7 churn oranı)
churnOzellikler, churnEtiketler = make_classification(
    n_samples=3000, n_features=10, weights=[0.93, 0.07], random_state=33
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.3, stratify=churnEtiketler,
    random_state=33
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xEgitim, yEgitim)
# predict_proba: her örnek için pozitif sınıf olasılığı
olasilikTahminleri = model.predict_proba(xTest)[:, 1]

# ROC eğrisi için FPR/TPR değerleri
fprDegerleri, tprDegerleri, _ = roc_curve(yTest, olasilikTahminleri)
rocAucDegeri = roc_auc_score(yTest, olasilikTahminleri)

# PR eğrisi: AP basamak toplamıdır, trapez alanı ayrıca hesaplanır
kesinlikDizisi, duyarlilikDizisi, _ = precision_recall_curve(
    yTest, olasilikTahminleri
)
apDegeri = average_precision_score(yTest, olasilikTahminleri)
trapezPrAuc = auc(duyarlilikDizisi, kesinlikDizisi)
pozitifOrani = yTest.mean()  # PR eğrisinde rastgele modelin taban çizgisi

sekil, eksenler = plt.subplots(1, 2, figsize=(11, 4.5))

eksenler[0].plot(
    fprDegerleri, tprDegerleri, color="#277BC7", label=f"ROC-AUC={rocAucDegeri:.3f}"
)
eksenler[0].plot([0, 1], [0, 1], "--", color="gray", label="Rastgele tahmin")
eksenler[0].set_xlabel("Yanlış Pozitif Oranı (FPR)")
eksenler[0].set_ylabel("Gerçek Pozitif Oranı (TPR)")
eksenler[0].set_title("ROC Eğrisi")
eksenler[0].legend(loc="lower right")

eksenler[1].plot(
    duyarlilikDizisi, kesinlikDizisi, color="#D6356C", drawstyle="steps-post",
    label=f"AP={apDegeri:.3f}"
)
eksenler[1].axhline(
    pozitifOrani, linestyle="--", color="gray",
    label=f"Rastgele tahmin (pozitif oranı={pozitifOrani:.3f})"
)
eksenler[1].set_xlabel("Duyarlılık (Recall)")
eksenler[1].set_ylabel("Kesinlik (Precision)")
eksenler[1].set_title("Kesinlik-Duyarlılık (PR) Eğrisi")
eksenler[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig("roc_pr_egrileri.png", dpi=200)

print(f"ROC-AUC: {rocAucDegeri:.3f}")
print(f"Ortalama kesinlik (AP): {apDegeri:.3f}")
print(f"Trapez PR-AUC: {trapezPrAuc:.3f}")
print(f"Pozitif oranı (PR taban çizgisi): {pozitifOrani:.3f}")
# Çıktı:
# ROC-AUC: 0.907
# Ortalama kesinlik (AP): 0.475
# Trapez PR-AUC: 0.467
# Pozitif oranı (PR taban çizgisi): 0.072