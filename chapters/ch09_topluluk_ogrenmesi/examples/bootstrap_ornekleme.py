import numpy as np
from collections import Counter

# Rastgele üretici sabitlenir ki sonuçlar tekrar üretilebilir olsun
rng = np.random.default_rng(seed=42)

# Orijinal veri setini temsil eden 10 müşteri kimliği (0-9)
musteriKimlikleri = np.arange(10)
print("Orijinal veri seti:", musteriKimlikleri)

# Bootstrap örneklemi: yerine koyarak (replace=True), orijinal ile aynı boyutta
bootstrapOrnegi = rng.choice(
    musteriKimlikleri, size=len(musteriKimlikleri), replace=True
)
print("Bootstrap örneği   :", bootstrapOrnegi)

# Kaç kez tekrar eden gözlem var, Counter ile sayıyoruz
tekrarSayaci = Counter(bootstrapOrnegi)
tekrarlar = {int(k): v for k, v in sorted(tekrarSayaci.items())}
print("Tekrar sayıları     :", tekrarlar)

# OOB (Out-of-Bag) gözlemler: bootstrap örneğine hiç girmeyen kimlikler
oobGozlemler = set(musteriKimlikleri) - set(bootstrapOrnegi)
print("OOB (dışarıda kalan):", sorted(int(k) for k in oobGozlemler))
print(f"OOB oranı: {len(oobGozlemler) / len(musteriKimlikleri):.1%}")

# Çıktı:
# Orijinal veri seti: [0 1 2 3 4 5 6 7 8 9]
# Bootstrap örneği   : [0 7 6 4 4 8 0 6 2 0]
# Tekrar sayıları     : {0: 3, 2: 1, 4: 2, 6: 2, 7: 1, 8: 1}
# OOB (dışarıda kalan): [1, 3, 5, 9]
# OOB oranı: 40.0%