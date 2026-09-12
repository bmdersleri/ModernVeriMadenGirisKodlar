# market_basket_analiz.py — Blok 7: Apriori vs FP-Growth çalışma süresi karşılaştırması
# (Bolumun bagimsiz calisabilmesi icin islemMatrisi burada tekrar olusturulur)
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

islemListesi = [
    ["ekmek", "sut", "yumurta"],
    ["ekmek", "tereyagi"],
    ["sut", "yumurta", "peynir"],
    ["ekmek", "sut", "tereyagi", "yumurta"],
    ["peynir", "yumurta"],
    ["ekmek", "sut"],
    ["ekmek", "tereyagi", "recel"],
    ["sut", "yumurta"],
    ["ekmek", "sut", "yumurta", "peynir"],
    ["tereyagi", "recel"],
    ["ekmek", "tereyagi", "sut"],
    ["yumurta", "peynir", "sut"],
    ["ekmek", "sut", "yumurta"],
    ["ekmek", "recel"],
    ["sut", "peynir"],
    ["ekmek", "sut", "yumurta", "tereyagi"],
    ["yumurta", "sut"],
    ["ekmek", "tereyagi"],
]

urunKodlayici = TransactionEncoder()
kodlanmisDizi = urunKodlayici.fit(islemListesi).transform(islemListesi)
islemMatrisi = pd.DataFrame(kodlanmisDizi, columns=urunKodlayici.columns_)
from mlxtend.frequent_patterns import apriori, fpgrowth

import time

def sureOlc(fonksiyon, *argumanlar, **anahtarKelimeArgumanlar):
    # Bir fonksiyonun çalışma süresini saniye cinsinden ölçen küçük yardımcı.
    baslangicZamani = time.perf_counter()
    sonuc = fonksiyon(*argumanlar, **anahtarKelimeArgumanlar)
    bitisZamani = time.perf_counter()
    return sonuc, bitisZamani - baslangicZamani


# Aynı veri, aynı eşik, tekrarlanan koşularda ortalama süre alınır.
tekrarSayisi = 50
aprioriToplamSure = 0.0
fpGrowthToplamSure = 0.0

for _ in range(tekrarSayisi):
    _, gecenApriori = sureOlc(
        apriori, islemMatrisi, min_support=0.15, use_colnames=True
    )
    _, gecenFpGrowth = sureOlc(
        fpgrowth, islemMatrisi, min_support=0.15, use_colnames=True
    )
    aprioriToplamSure += gecenApriori
    fpGrowthToplamSure += gecenFpGrowth

print(f"Apriori ortalama süre: {aprioriToplamSure / tekrarSayisi * 1000:.3f} ms")
print(f"FP-Growth ortalama süre: {fpGrowthToplamSure / tekrarSayisi * 1000:.3f} ms")
# Çıktı (mutlak değerler donanıma göre değişir, oran daha önemlidir):
# Apriori ortalama süre: 0.741 ms
# FP-Growth ortalama süre: 0.474 ms