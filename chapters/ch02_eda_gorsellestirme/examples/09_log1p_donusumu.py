# CODE_META: id=ch02-09, validation_mode=runnable
# File: 09_log1p_donusumu.py

import numpy as np
import pandas as pd

# log1p dönüşümü sağ kuyruğu kısaltır; çarpıklık dönüşümden önce ve sonra ölçülür.
seriler = {
    "Şekil 2.2 verisi": pd.Series([8, 10, 12, 12, 14, 15, 18, 20, 25, 30]),
    "Çarpıklık verisi": pd.Series([5, 6, 7, 8, 8, 9, 10, 11, 12, 28]),
}
for ad, seri in seriler.items():
    donusmus = np.log1p(seri)
    print(f"{ad:<16}: çarpıklık {seri.skew():.2f} -> {donusmus.skew():.2f}")

# Çıktı:
# Şekil 2.2 verisi: çarpıklık 0.90 -> 0.25
# Çarpıklık verisi: çarpıklık 2.54 -> 1.50