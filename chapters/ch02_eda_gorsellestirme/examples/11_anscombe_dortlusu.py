# CODE_META: id=ch02-11, validation_mode=runnable
# File: 11_anscombe_dortlusu.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Anscombe'un (1973) dört veri kümesi; I, II ve III aynı x değerlerini paylaşır.
x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
anscombe = {
    "I": (x, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": (x, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (x, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8],
           [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}

figur, eksenler = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
for eksen, (ad, (xs, ys)) in zip(eksenler.flat, anscombe.items()):
    xs, ys = pd.Series(xs), pd.Series(ys)
    r = xs.corr(ys)
    egim, kesisim = np.polyfit(xs, ys, 1)
    print(f"{ad:>3}: ort(x)={xs.mean():.2f} var(x)={xs.var():.2f} "
          f"ort(y)={ys.mean():.2f} var(y)={ys.var():.1f} r={r:.3f} "
          f"y={kesisim:.2f}+{egim:.3f}x")
    eksen.scatter(xs, ys)
    eksen.plot([3, 20], [kesisim + egim * 3, kesisim + egim * 20], color="red")
    eksen.set_title(f"Küme {ad} (r = {r:.3f})")
plt.tight_layout()
plt.show()