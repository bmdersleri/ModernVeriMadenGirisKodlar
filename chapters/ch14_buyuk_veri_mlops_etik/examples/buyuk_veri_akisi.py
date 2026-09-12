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

def kayitlari_oku(dosya_yolu: Path):
    with dosya_yolu.open("r", encoding="utf-8", newline="") as dosya:
        for satir in csv.DictReader(dosya):
            yield satir

def ozet_uret(dosya_yolu: Path) -> None:
    kayip_sayac = Counter()
    toplam_kayit = 0

    for kayit in kayitlari_oku(dosya_yolu):
        try:
            kayip_durumu = kayit["Churn"].strip()
            kayip_sayac[kayip_durumu] += 1
            toplam_kayit += 1
        except KeyError:
            print("Uyarı: Churn alanı bulunamayan kayıt atlandı.")

    print(f"İşlenen kayıt: {toplam_kayit}")
    print(f"Kayıp dağılımı: {dict(kayip_sayac)}")

if __name__ == "__main__":
    ornek_dosya = Path("telco_churn_ornek.csv")
    ornek_veri_dosyasi_olustur(ornek_dosya)
    ozet_uret(ornek_dosya)