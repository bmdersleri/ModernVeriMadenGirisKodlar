# CODE_META: id=ch02-08, validation_mode=runnable
# File: 08_kova_sayisi.py

import numpy as np
import matplotlib.pyplot as plt

# Aynı on çalışma saati üç farklı kova sayısıyla çizilir.
# Veri değişmez; yalnızca histogramın görünümü değişir.
calisma_saati = [8, 10, 12, 12, 14, 15, 18, 20, 25, 30]

figur, eksenler = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for eksen, kova in zip(eksenler, [3, 5, 10]):
    sayimlar, _ = np.histogram(calisma_saati, bins=kova)
    print(f"{kova:>2} kova: {sayimlar.tolist()}")
    eksen.hist(calisma_saati, bins=kova, color="steelblue", edgecolor="black")
    eksen.set_title(f"{kova} kova")
    eksen.set_xlabel("Çalışma saati")
eksenler[0].set_ylabel("Öğrenci sayısı")
plt.tight_layout()
plt.show()

# Çıktı:
#  3 kova: [6, 2, 2]
#  5 kova: [4, 2, 2, 1, 1]
# 10 kova: [2, 2, 1, 1, 1, 1, 0, 1, 0, 1]