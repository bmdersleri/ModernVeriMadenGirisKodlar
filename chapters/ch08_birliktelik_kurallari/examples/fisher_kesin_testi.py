# fisher_kesin_testi.py — Fisher'in kesin testiyle kuralın tesadüf olasılığını sınamak
from scipy.stats import fisher_exact
from market_basket_onehot import islemMatrisi

def dortluTablo(oncul, sonuc):
    # Satırlar: X var / yok; sütunlar: Y var / yok.
    x = islemMatrisi[oncul].all(axis=1)
    y = islemMatrisi[sonuc].all(axis=1)
    return [[int((x & y).sum()), int((x & ~y).sum())],
            [int((~x & y).sum()), int((~x & ~y).sum())]]

for oncul, sonuc in [(["ekmek", "yumurta"], ["sut"]), (["yumurta"], ["sut"])]:
    tablo = dortluTablo(oncul, sonuc)
    # Tek yönlü test: birlikte görülme bağımsızlıkta beklenenden sık mı?
    _, pDegeri = fisher_exact(tablo, alternative="greater")
    print(f"{', '.join(oncul)} -> {', '.join(sonuc)}: tablo={tablo}, p={pDegeri:.3f}")
# Çıktı:
# ekmek, yumurta -> sut: tablo=[[5, 0], [7, 6]], p=0.092
# yumurta -> sut: tablo=[[9, 1], [3, 5]], p=0.032
