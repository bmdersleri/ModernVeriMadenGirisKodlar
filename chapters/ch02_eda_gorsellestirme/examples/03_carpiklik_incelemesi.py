# CODE_META: id=ch02-03, validation_mode=runnable
# File: 03_carpiklik_incelemesi.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Sağdaki birkaç büyük değer pozitif çarpıklık oluşturur.
# Seri, öğrencilerin haftalık çalışma saatlerini temsil eder.
# Çarpıklık değeri histogramla birlikte yorumlanmalıdır.
calisma_saatleri = pd.Series([5, 6, 7, 8, 8, 9, 10, 11, 12, 28])

carpiklik_degeri = calisma_saatleri.skew()
print(f"Çarpıklık: {carpiklik_degeri:.2f}")
print(f"Ortalama: {calisma_saatleri.mean():.2f}")
print(f"Medyan: {calisma_saatleri.median():.2f}")

plt.hist(calisma_saatleri, bins=5, color="orange", edgecolor="black")
plt.title("Çalışma saati çarpıklığı")
plt.xlabel("Haftalık çalışma saati")
plt.ylabel("Sıklık")
plt.show()

# Çıktı:
# Çarpıklık: 2.54
# Ortalama: 10.40
# Medyan: 8.50