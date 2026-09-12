import math

def gini_hesapla(sinif_sayilari):
    """Bir dugumdeki sinif dagilimindan Gini indeksini hesaplar."""
    toplam = sum(sinif_sayilari)
    if toplam == 0:
        return 0.0
    olasiliklar = [sayi / toplam for sayi in sinif_sayilari]
    return 1 - sum(p ** 2 for p in olasiliklar)

def entropi_hesapla(sinif_sayilari):
    """Bir dugumdeki sinif dagilimindan entropiyi (bit cinsinden) hesaplar."""
    toplam = sum(sinif_sayilari)
    if toplam == 0:
        return 0.0
    olasiliklar = [sayi / toplam for sayi in sinif_sayilari if sayi > 0]
    return -sum(p * math.log2(p) for p in olasiliklar)

# Bolunmeden once: 100 musteri, 40 ayrilan (churn), 60 kalan
ebeveyn_dugum = [40, 60]

# Bolunme sonrasi sol dal: kisa sozlesmeli musteriler (cogu ayrilan)
sol_dal = [35, 15]
# Bolunme sonrasi sag dal: uzun sozlesmeli musteriler (cogu kalan)
sag_dal = [5, 45]

gini_ebeveyn = gini_hesapla(ebeveyn_dugum)
gini_sol = gini_hesapla(sol_dal)
gini_sag = gini_hesapla(sag_dal)

entropi_ebeveyn = entropi_hesapla(ebeveyn_dugum)
entropi_sol = entropi_hesapla(sol_dal)
entropi_sag = entropi_hesapla(sag_dal)

# Agirlikli ortalama ile bolunme sonrasi impurity hesabi
toplam_sol = sum(sol_dal)
toplam_sag = sum(sag_dal)
toplam_ornek = toplam_sol + toplam_sag

gini_bolunme_sonrasi = (
    (toplam_sol / toplam_ornek) * gini_sol + (toplam_sag / toplam_ornek) * gini_sag
)
entropi_bolunme_sonrasi = (
    (toplam_sol / toplam_ornek) * entropi_sol
    + (toplam_sag / toplam_ornek) * entropi_sag
)
bilgi_kazanimi = entropi_ebeveyn - entropi_bolunme_sonrasi

print(
    f"Ebeveyn Gini: {gini_ebeveyn:.3f}, "
    f"Bolunme sonrasi Gini: {gini_bolunme_sonrasi:.3f}"
)
print(
    f"Ebeveyn Entropi: {entropi_ebeveyn:.3f}, "
    f"Bolunme sonrasi Entropi: {entropi_bolunme_sonrasi:.3f}"
)
print(f"Bilgi kazanimi: {bilgi_kazanimi:.3f} bit")
# Çıktı: Ebeveyn Gini: 0.480, Bolunme sonrasi Gini: 0.300
# Çıktı: Ebeveyn Entropi: 0.971, Bolunme sonrasi Entropi: 0.675
# Çıktı: Bilgi kazanimi: 0.296 bit