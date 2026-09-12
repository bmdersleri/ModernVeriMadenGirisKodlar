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
print("Tekrar sayıları     :", dict(sorted(tekrarSayaci.items())))

# OOB (Out-of-Bag) gözlemler: bootstrap örneğine hiç girmeyen kimlikler
oobGozlemler = set(musteriKimlikleri) - set(bootstrapOrnegi)
print("OOB (dışarıda kalan):", sorted(oobGozlemler))
print(f"OOB oranı: {len(oobGozlemler) / len(musteriKimlikleri):.1%}")

# Çıktı:
# Orijinal veri seti: [0 1 2 3 4 5 6 7 8 9]
# Bootstrap örneği   : [0 7 6 4 4 8 0 6 2 0]
# Tekrar sayıları     : {np.int64(0): 3, np.int64(2): 1, np.int64(4): 2,
# np.int64(6): 2, np.int64(7): 1, np.int64(8): 1}
# OOB (dışarıda kalan): [np.int64(1), np.int64(3), np.int64(5), np.int64(9)]
# OOB oranı: 40.0%