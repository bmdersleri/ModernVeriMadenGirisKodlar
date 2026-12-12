# File: HataAyiklama.py
# Eşik karşılaştırmasında veri türü hatası vardır.
# Bölme işlemi sıfıra bölme riski taşır.
# Gizli bilgi doğrudan ekrana yazdırılmamalıdır.

def risk_orani_hesapla(olumlu_sayi, toplam_sayi):
    return olumlu_sayi / toplam_sayi

musteri_telefonu = "05321234567"
kayma_farki = "12.5"
if kayma_farki > 10:
    print("UYARI:", musteri_telefonu)

print(risk_orani_hesapla(3, 0))
# Sonuç: Program hata vermeden güvenli uyarı üretmelidir.
# Sonuç: Telefon numarası görünmemelidir.