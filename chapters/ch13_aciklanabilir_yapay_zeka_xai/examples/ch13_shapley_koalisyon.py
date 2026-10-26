# File: ch13_shapley_koalisyon.py
# Müşteri 301'in SHAP katkılarını koalisyon değerlerinden elle hesaplar.
# v(S): yalnızca S'deki özellikler bilinirken ormanın beklenen tahmini.

from itertools import permutations

import numpy as np

from ch13_kara_kutu_model import kara_kutu_modeli, test_ozellikleri

ozellik_adlari = list(test_ozellikleri.columns)
musteri = test_ozellikleri.iloc[0].to_numpy()  # satır 301


def agac_beklentisi(agac, bilinenler, dugum=0):
    """Bilinmeyen özellikte iki dalı örnek sayısıyla ağırlıklı ortalar."""
    sol, sag = agac.children_left[dugum], agac.children_right[dugum]
    if sol == -1:  # yaprak: ayrılma sınıfının oranı
        return agac.value[dugum, 0, 1]
    ozellik = agac.feature[dugum]
    if ozellik in bilinenler:
        sonraki = sol if musteri[ozellik] <= agac.threshold[dugum] else sag
        return agac_beklentisi(agac, bilinenler, sonraki)
    n = agac.weighted_n_node_samples
    return (n[sol] * agac_beklentisi(agac, bilinenler, sol)
            + n[sag] * agac_beklentisi(agac, bilinenler, sag)) / n[dugum]


def v(bilinenler):
    """Koalisyon değeri: 200 ağacın beklentilerinin ortalaması."""
    return np.mean([agac_beklentisi(t.tree_, set(bilinenler))
                    for t in kara_kutu_modeli.estimators_])


print(f"v(∅) = {v([]):.3f}   v(tenure) = {v([0]):.3f}"
      f"   v(hepsi) = {v([0, 1, 2]):.3f}")
print(f"{'Ekleniş sırası':<40}"
      + "".join(f"{ad:>8}" for ad in ["tenure", "Monthly", "Total"]))
marjinaller = []
for sira in permutations(range(3)):
    bilinen, satir = [], [0.0, 0.0, 0.0]
    for ozellik in sira:
        satir[ozellik] = v(bilinen + [ozellik]) - v(bilinen)
        bilinen.append(ozellik)
    marjinaller.append(satir)
    adlar = " → ".join(ozellik_adlari[i] for i in sira)
    print(f"{adlar:<40}" + "".join(f"{m:+8.3f}" for m in satir))
print(f"{'Ortalama (Shapley değeri φ)':<40}"
      + "".join(f"{m:+8.3f}" for m in np.mean(marjinaller, axis=0)))