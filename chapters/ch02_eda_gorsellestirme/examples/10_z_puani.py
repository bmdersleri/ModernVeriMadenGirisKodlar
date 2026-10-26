# CODE_META: id=ch02-10, validation_mode=runnable
# File: 10_z_puani.py

import pandas as pd

# z-puanı, değerin ortalamadan kaç standart sapma uzakta olduğunu gösterir.
# Normal dağılımda değerlerin yaklaşık %68'i |z| <= 1 aralığındadır.
seriler = {
    "Şekil 2.2 verisi": pd.Series([8, 10, 12, 12, 14, 15, 18, 20, 25, 30]),
    "Çarpıklık verisi": pd.Series([5, 6, 7, 8, 8, 9, 10, 11, 12, 28]),
}
for ad, seri in seriler.items():
    z = (seri - seri.mean()) / seri.std()
    oran = (z.abs() <= 1).mean()
    print(f"{ad:<16}: en büyük z = {z.max():.2f}, |z| <= 1 oranı = {oran:.0%}")

# Çıktı:
# Şekil 2.2 verisi: en büyük z = 1.96, |z| <= 1 oranı = 70%
# Çarpıklık verisi: en büyük z = 2.69, |z| <= 1 oranı = 90%