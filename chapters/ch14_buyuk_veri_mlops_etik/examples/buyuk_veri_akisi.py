# File: buyuk_veri_akisi.py
import csv
import random
from collections import Counter
from pathlib import Path

# Büyük dosya yerine kayıtlar parça parça okunur.
# Sayaç, müşteri kaybı durumlarının dağılımını tutar.
# Hatalı satırlar işlemeyi tamamen durdurmaz.
# Gerçek üretimde bu dosya harici bir kaynaktan gelir; burada akış
# mantığını göstermek için küçük bir örnek dosya sentetik olarak üretilir.

def ornek_veri_dosyasi_olustur(dosya_yolu: Path, kayit_sayisi: int = 500) -> None:
    rastgele = random.Random(42)
    with dosya_yolu.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=["MusteriKodu", "Churn"])
        yazici.writeheader()
        for i in range(kayit_sayisi):
            durum = "Yes" if rastgele.random() < 0.27 else "No"
            yazici.writerow({"MusteriKodu": f"M-{i:04d}", "Churn": durum})
        # Gerçek veride görülebilecek eksik alanlı (kısa) bir satır eklenir.
        dosya.write("M-HATALI\n")

def kayitlari_oku(dosya_yolu: Path):
    with dosya_yolu.open("r", encoding="utf-8", newline="") as dosya:
        for satir in csv.DictReader(dosya):
            yield satir

def ozet_uret(dosya_yolu: Path) -> None:
    kayip_sayac = Counter()
    toplam_kayit = 0
    atlanan_kayit = 0

    for kayit in kayitlari_oku(dosya_yolu):
        # Kısa satırda DictReader eksik alana None yazar; KeyError oluşmaz.
        kayip_durumu = (kayit.get("Churn") or "").strip()
        if not kayip_durumu:
            atlanan_kayit += 1
            continue
        kayip_sayac[kayip_durumu] += 1
        toplam_kayit += 1

    print(f"İşlenen kayıt: {toplam_kayit}")
    print(f"Atlanan kayıt: {atlanan_kayit}")
    print(f"Kayıp dağılımı: {dict(kayip_sayac)}")

if __name__ == "__main__":
    ornek_dosya = Path("telco_churn_ornek.csv")
    ornek_veri_dosyasi_olustur(ornek_dosya)
    ozet_uret(ornek_dosya)
