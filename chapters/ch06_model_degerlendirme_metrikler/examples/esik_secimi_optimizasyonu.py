# esik_secimi_optimizasyonu.py
# Varsayılan 0.5 eşiğini tarayarak precision/recall/F1 dengesini
# iş hedefine göre kaydırma

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

churnOzellikler, churnEtiketler = make_classification(
    n_samples=2500, n_features=10, weights=[0.87, 0.13], random_state=64
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.3, stratify=churnEtiketler,
    random_state=64
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xEgitim, yEgitim)
olasilikTahminleri = model.predict_proba(xTest)[:, 1]

# 0.1'den 0.9'a kadar eşik değerlerini tara
esikAdaylari = np.arange(0.1, 0.95, 0.05)
sonucSatirlari = []
for esikDegeri in esikAdaylari:
    tahminEsikli = (olasilikTahminleri >= esikDegeri).astype(int)
    sonucSatirlari.append({
        "esik": round(esikDegeri, 2),
        "kesinlik": round(precision_score(yTest, tahminEsikli, zero_division=0), 3),
        "duyarlilik": round(recall_score(yTest, tahminEsikli, zero_division=0), 3),
        "f1_skor": round(f1_score(yTest, tahminEsikli, zero_division=0), 3),
    })

esikTablosu = pd.DataFrame(sonucSatirlari)
enIyiSatir = esikTablosu.loc[esikTablosu["f1_skor"].idxmax()]

print(esikTablosu.to_string(index=False))
print(f"\nEn iyi eşik (F1'e göre): {enIyiSatir['esik']}")
# Çıktı:
#  esik  kesinlik  duyarlilik  f1_skor
#  0.10     0.331       0.970    0.494
#  ...
#  0.35     0.478       0.960    0.638
#  ...
#  0.90     0.648       0.350    0.455
#
# En iyi eşik (F1'e göre): 0.65