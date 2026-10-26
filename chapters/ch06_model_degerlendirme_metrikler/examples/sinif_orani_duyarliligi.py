# sinif_orani_duyarliligi.py
# Negatif sınıf büyürken ROC-AUC ile ortalama kesinliğin (AP) davranışı

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, roc_auc_score

rng = np.random.default_rng(42)
pozitifSkor = rng.normal(1.5, 1.0, 300)    # 300 ayrılan müşterinin model skoru
negatifSkor = rng.normal(0.0, 1.0, 3000)   # 3000 kalan müşterinin model skoru

for carpan in (1, 10):
    # Negatifler aynen çoğaltılır: iki sınıfın skor dağılımı değişmez
    skorlar = np.concatenate([pozitifSkor, np.tile(negatifSkor, carpan)])
    etiketler = np.concatenate([np.ones(300), np.zeros(3000 * carpan)])
    tahmin = (skorlar >= 1.0).astype(int)  # sabit eşik: skor >= 1.0
    print(
        f"Negatif x{carpan:<2} pozitif oranı={etiketler.mean():.3f}  "
        f"ROC-AUC={roc_auc_score(etiketler, skorlar):.3f}  "
        f"AP={average_precision_score(etiketler, skorlar):.3f}  "
        f"kesinlik(eşik 1.0)={precision_score(etiketler, tahmin):.3f}"
    )
# Çıktı:
# Negatif x1  pozitif oranı=0.091  ROC-AUC=0.861  AP=0.436  kesinlik(eşik 1.0)=0.315
# Negatif x10 pozitif oranı=0.010  ROC-AUC=0.861  AP=0.125  kesinlik(eşik 1.0)=0.044