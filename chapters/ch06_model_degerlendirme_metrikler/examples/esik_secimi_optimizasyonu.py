# esik_secimi_optimizasyonu.py
# Eşiği doğrulama kümesinde seç, test kümesinde yalnız bir kez raporla

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

churnOzellikler, churnEtiketler = make_classification(
    n_samples=2500, n_features=10, weights=[0.87, 0.13], random_state=64
)
# Üç rol: eğitim %60, doğrulama %20, dış test %20
xGelistirme, xTest, yGelistirme, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.2, stratify=churnEtiketler,
    random_state=64
)
xEgitim, xDogrulama, yEgitim, yDogrulama = train_test_split(
    xGelistirme, yGelistirme, test_size=0.25, stratify=yGelistirme,
    random_state=64
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xEgitim, yEgitim)
olasilikDogrulama = model.predict_proba(xDogrulama)[:, 1]

# Kaçırılan müşteri (FN), gereksiz tekliften (FP) 3 kat pahalı
MALIYET_FP, MALIYET_FN = 1, 3
sonucSatirlari = []
for esikDegeri in np.round(np.arange(0.1, 0.95, 0.05), 2):
    tahminEsikli = (olasilikDogrulama >= esikDegeri).astype(int)
    tn, fp, fn, tp = confusion_matrix(yDogrulama, tahminEsikli).ravel()
    sonucSatirlari.append({
        "esik": esikDegeri,
        "kesinlik": round(
            precision_score(yDogrulama, tahminEsikli, zero_division=0), 3
        ),
        "duyarlilik": round(recall_score(yDogrulama, tahminEsikli), 3),
        "f1_skor": round(f1_score(yDogrulama, tahminEsikli), 3),
        "maliyet": int(MALIYET_FP * fp + MALIYET_FN * fn),
    })

esikTablosu = pd.DataFrame(sonucSatirlari)
print(esikTablosu.to_string(index=False))
f1Esigi = esikTablosu.loc[esikTablosu["f1_skor"].idxmax(), "esik"]
maliyetEsigi = esikTablosu.loc[esikTablosu["maliyet"].idxmin(), "esik"]
print(f"\nDoğrulamada seçilen eşik (F1): {f1Esigi}, (maliyet): {maliyetEsigi}")

# Dış test: eşikler donduruldu, test yalnız raporlama için açılır
olasilikTest = model.predict_proba(xTest)[:, 1]
for esik in (0.5, f1Esigi):
    testF1 = f1_score(yTest, (olasilikTest >= esik).astype(int))
    print(f"Test F1 (eşik={esik}): {testF1:.3f}")

# Aynı seçimi iç çapraz doğrulamayla otomatikleştiren sınıf (sklearn >= 1.5)
ayarliModel = TunedThresholdClassifierCV(
    LogisticRegression(max_iter=500, class_weight="balanced"),
    scoring="f1", cv=5, random_state=64,
).fit(xGelistirme, yGelistirme)
print(f"TunedThresholdClassifierCV eşiği: {ayarliModel.best_threshold_:.2f}")
# Çıktı:
#  esik  kesinlik  duyarlilik  f1_skor  maliyet
#  0.10     0.319       0.985    0.482      144
#  0.15     0.357       0.970    0.522      123
#  0.20     0.387       0.970    0.553      109
#  0.25     0.411       0.970    0.578       99
#  0.30     0.442       0.970    0.607       88
#  0.35     0.461       0.970    0.625       82
#  0.40     0.492       0.970    0.653       73
#  0.45     0.504       0.955    0.660       72
#  0.50     0.542       0.955    0.692       63
#  0.55     0.550       0.910    0.685       68
#  0.60     0.588       0.896    0.710       63
#  0.65     0.632       0.896    0.741       56
#  0.70     0.667       0.896    0.764       51
#  0.75     0.675       0.806    0.735       65
#  0.80     0.683       0.642    0.662       92
#  0.85     0.628       0.403    0.491      136
#  0.90     0.613       0.284    0.388      156
#
# Doğrulamada seçilen eşik (F1): 0.7, (maliyet): 0.7
# Test F1 (eşik=0.5): 0.714
# Test F1 (eşik=0.7): 0.762
# TunedThresholdClassifierCV eşiği: 0.71