# File: ch13_lime_mekanizma.py
# LIME'ın bölmelerini, yakınlık ağırlıklarını ve tohum kararlılığını gösterir.

import numpy as np
from lime.lime_tabular import LimeTabularExplainer

from ch13_kara_kutu_model import (
    ayrilma_olasiliklari, egitim_ozellikleri, test_ozellikleri
)

# 1) Bölmeler: her özellik eğitim verisinin çeyreklerine göre dört bölmeye ayrılır.
ceyrekler = np.percentile(egitim_ozellikleri, [25, 50, 75], axis=0)
for sira, ozellik_adi in enumerate(egitim_ozellikleri.columns):
    sinirlar = " / ".join(f"{c:.2f}" for c in ceyrekler[:, sira])
    print(f"{ozellik_adi}: çeyrek sınırları {sinirlar}")

# 2) Yakınlık: örnek, müşteriyle kaç özellikte farklı bölmede? d = √(sayı)
genislik = 0.75 * np.sqrt(3)
print(f"Çekirdek genişliği: {genislik:.3f}")
for farkli in range(4):
    d = np.sqrt(farkli)
    print(f"{farkli} farklı bölme: d = {d:.3f}, "
          f"ağırlık = {np.sqrt(np.exp(-d**2 / genislik**2)):.3f}")

# 3) Kararlılık: 11 tohumda tenure katsayısının aralığı
musteri = test_ozellikleri.iloc[0].values
for ornek_sayisi in [5000, 50]:
    katsayilar = []
    for tohum in [42, *range(10)]:
        aciklayici = LimeTabularExplainer(
            egitim_ozellikleri.values,
            feature_names=egitim_ozellikleri.columns.tolist(),
            mode="classification", random_state=tohum
        )
        aciklama = aciklayici.explain_instance(
            musteri, ayrilma_olasiliklari,
            num_features=3, num_samples=ornek_sayisi
        )
        katsayilar.append(dict(aciklama.as_map()[1])[0])  # 0 = tenure
    print(f"{ornek_sayisi} örnek: tenure katsayısı "
          f"{min(katsayilar):.3f} – {max(katsayilar):.3f}")