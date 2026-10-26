# File: veri_kaymasi_izleme.py
from statistics import mean

# Referans dönem eğitim verisini temsil eder.
# Güncel dönem üretimdeki yeni kayıtları temsil eder.
# Yalnız girdi izlenir: bu bir veri (girdi) kayması denetimidir.
# Eşik aşılırsa insan incelemesi başlatılır.

def ortalama_farki_hesapla(referans_degerler, guncel_degerler) -> float:
    return abs(mean(referans_degerler) - mean(guncel_degerler))

def kayma_raporu_uret(referans_degerler, guncel_degerler, esik: float) -> None:
    fark = ortalama_farki_hesapla(referans_degerler, guncel_degerler)
    durum = "UYARI" if fark > esik else "NORMAL"

    print(f"Referans ortalama: {mean(referans_degerler):.2f}")
    print(f"Güncel ortalama: {mean(guncel_degerler):.2f}")
    print(f"Kayma farkı: {fark:.2f} | Durum: {durum}")
    if durum == "UYARI":
        print("İnsan incelemesi gereklidir.")

referans_aylik_ucret = [45, 51, 54, 62, 67]
guncel_aylik_ucret = [58, 64, 71, 76, 82]
kayma_raporu_uret(referans_aylik_ucret, guncel_aylik_ucret, esik=8.0)