# File: psi_izleme.py
import math

import numpy as np

# Animasyon sayfasının üretim kuralı: ayda 250 müşteri, ortalama 65 çevresinde
# mevsimle dalgalanır, standart sapma 15; "yalnız yayılım" senaryosunda
# 15. aydan sonra standart sapma 30'a çıkar, ortalama aynı kalır.
AY_BASINA = 250
EPS = 0.0001  # boş bölmede q yerine kullanılan küçük pay


def aylik_ucretler(ay: int, z: np.ndarray, sapma: float) -> np.ndarray:
    ortalama = 65 + 2.5 * math.sin(2 * math.pi * (ay - 1) / 12)
    return np.round(np.clip(ortalama + sapma * z, 18, 120), 2)


def bolme_sayilari(degerler: np.ndarray, sinirlar: np.ndarray) -> np.ndarray:
    return np.bincount(np.searchsorted(sinirlar, degerler, side="right"), minlength=10)


def psi_terimi(p: float, q: float) -> float:
    q = q if q > 0 else EPS  # q = 0 olursa ln(q / p) tanımsızdır
    return (q - p) * math.log(q / p)


rng = np.random.default_rng(2)  # sayfanın verisiyle aynı tohum
z_degerleri = []
for _ in range(18):
    z_degerleri.append(rng.standard_normal(AY_BASINA))
    rng.random(AY_BASINA)  # sayfada etiketler için çekilir; burada kullanılmaz

referans = np.concatenate([aylik_ucretler(ay, z_degerleri[ay - 1], 15.0)
                           for ay in range(1, 7)])
guncel = aylik_ucretler(18, z_degerleri[17], 30.0)  # ay 18, yayılım iki katı

print(f"Ortalama farkı: {abs(guncel.mean() - referans.mean()):.2f}")
print(f"Std: {referans.std(ddof=1):.2f} -> {guncel.std(ddof=1):.2f}")

# Bölmeler: referansın onda birlikleri (9 iç sınır, iki uç açık).
sinirlar = np.percentile(referans, [10, 20, 30, 40, 50, 60, 70, 80, 90])
p_paylar = bolme_sayilari(referans, sinirlar) / len(referans)
q_paylar = bolme_sayilari(guncel, sinirlar) / len(guncel)

toplam = 0.0
for i, (p, q) in enumerate(zip(p_paylar, q_paylar), start=1):
    terim = psi_terimi(p, q)
    toplam += terim
    print(f"Bölme {i:2d}: p={p:.3f}  q={q:.3f}  terim={terim:.3f}")
print(f"PSI = {toplam:.3f}")
print(f"Boş bölmenin tek başına terimi (p=0.1, q=0): {psi_terimi(0.1, 0.0):.3f}")