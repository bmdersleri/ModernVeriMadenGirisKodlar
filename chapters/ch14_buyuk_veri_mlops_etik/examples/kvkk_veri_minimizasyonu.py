# File: kvkk_veri_minimizasyonu.py
from dataclasses import dataclass, asdict

# Dataclass Python 3.7 ile standartlaşmıştır.
# Gereksiz kişisel alanlar model kaydına aktarılmaz.
# Telefon numarası yalnızca maskelenmiş biçimde gösterilir.

@dataclass
class GuvenliMusteriKaydi:
    musteri_kodu: str
    aylik_ucret: float
    sozlesme_suresi: int
    maskeli_telefon: str

def telefonu_maskele(telefon_no: str) -> str:
    return "*" * max(0, len(telefon_no) - 4) + telefon_no[-4:]

def modeli_icin_sadeleştir(ham_kayit: dict) -> dict:
    guvenli_kayit = GuvenliMusteriKaydi(
        musteri_kodu=ham_kayit["musteri_kodu"],
        aylik_ucret=ham_kayit["aylik_ucret"],
        sozlesme_suresi=ham_kayit["sozlesme_suresi"],
        maskeli_telefon=telefonu_maskele(ham_kayit["telefon_no"]),
    )
    return asdict(guvenli_kayit)

ham_kayit = {
    "musteri_kodu": "M-1042",
    "ad_soyad": "Elif Demir",
    "telefon_no": "05321234567",
    "aylik_ucret": 79.9,
    "sozlesme_suresi": 18,
}
print(modeli_icin_sadeleştir(ham_kayit))
# Çıktı: {'musteri_kodu': 'M-1042', 'aylik_ucret': 79.9, ...}
# Çıktı: Ad soyad alanı model kaydına alınmamıştır.