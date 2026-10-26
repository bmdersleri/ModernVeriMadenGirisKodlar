import math

def gini_hesapla(sinif_sayilari):
    """Bir düğümdeki sınıf dağılımından Gini indeksini hesaplar."""
    toplam = sum(sinif_sayilari)
    if toplam == 0:
        return 0.0
    olasiliklar = [sayi / toplam for sayi in sinif_sayilari]
    return 1 - sum(p ** 2 for p in olasiliklar)

def entropi_hesapla(sinif_sayilari):
    """Bir düğümdeki sınıf dağılımından entropiyi (bit cinsinden) hesaplar."""
    toplam = sum(sinif_sayilari)
    if toplam == 0:
        return 0.0
    olasiliklar = [sayi / toplam for sayi in sinif_sayilari if sayi > 0]
    return -sum(p * math.log2(p) for p in olasiliklar)

# Bölünmeden önce: 100 müşteri, 40 ayrılan (churn), 60 kalan
ebeveyn_dugum = [40, 60]

# Bölünme sonrası sol dal: kısa sözleşmeli müşteriler (çoğu ayrılan)
sol_dal = [35, 15]
# Bölünme sonrası sağ dal: uzun sözleşmeli müşteriler (çoğu kalan)
sag_dal = [5, 45]

gini_ebeveyn = gini_hesapla(ebeveyn_dugum)
gini_sol = gini_hesapla(sol_dal)
gini_sag = gini_hesapla(sag_dal)

entropi_ebeveyn = entropi_hesapla(ebeveyn_dugum)
entropi_sol = entropi_hesapla(sol_dal)
entropi_sag = entropi_hesapla(sag_dal)

# Ağırlıklı ortalama ile bölünme sonrası karışıklık (impurity) hesabı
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
    f"Bölünme sonrası Gini: {gini_bolunme_sonrasi:.3f}"
)
print(
    f"Ebeveyn Entropi: {entropi_ebeveyn:.3f}, "
    f"Bölünme sonrası Entropi: {entropi_bolunme_sonrasi:.3f}"
)
print(f"Bilgi kazanımı: {bilgi_kazanimi:.3f} bit")
# Çıktı: Ebeveyn Gini: 0.480, Bölünme sonrası Gini: 0.300
# Çıktı: Ebeveyn Entropi: 0.971, Bölünme sonrası Entropi: 0.675
# Çıktı: Bilgi kazanımı: 0.296 bit