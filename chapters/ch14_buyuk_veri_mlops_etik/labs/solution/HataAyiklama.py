# File: HataAyiklama.py
# Sayısal değer açıkça float türüne dönüştürülür.
# Sıfır payda için güvenli sonuç üretilir.
# Açık telefon numarası yerine takma adlı (pseudonymous) müşteri kodu
# kullanılır; bu kod KVKK bakımından hâlâ kişisel veridir.

def risk_orani_hesapla(olumlu_sayi: int, toplam_sayi: int) -> float:
    if toplam_sayi == 0:
        return 0.0
    return olumlu_sayi / toplam_sayi

musteri_kodu = "M-1042"
kayma_farki = float("12.5")

if kayma_farki > 10:
    print(f"UYARI: {musteri_kodu} segmentinde inceleme gerekli.")

print(f"Risk oranı: {risk_orani_hesapla(3, 0):.2f}")
