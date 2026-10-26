# performans_karsilastirmasi.py — Blok 7: Apriori ve FP-Growth çalışma süresi
import time

from mlxtend.frequent_patterns import apriori, fpgrowth

from market_basket_onehot import islemMatrisi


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
# Çıktı (örnek; mutlak süreler donanıma göre değişir):
# Apriori ortalama süre: 0.759 ms
# FP-Growth ortalama süre: 0.451 ms