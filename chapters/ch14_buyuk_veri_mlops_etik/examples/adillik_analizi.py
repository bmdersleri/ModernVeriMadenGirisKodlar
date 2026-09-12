# File: adillik_analizi.py
from collections import defaultdict

# Her kayıt tahmin, gerçek etiket ve grup içerir.
# Olumlu karar oranı grup bazında hesaplanır.
# Hata oranı farkı insan incelemesi için raporlanır.

def guvenli_oran(pay: int, payda: int) -> float:
    return pay / payda if payda else 0.0

def adillik_raporu_uret(kayitlar) -> None:
    grup_ozetleri = defaultdict(lambda: {"toplam": 0, "olumlu": 0, "hata": 0})

    for kayit in kayitlar:
        ozet = grup_ozetleri[kayit["grup"]]
        ozet["toplam"] += 1
        ozet["olumlu"] += int(kayit["tahmin"] == 1)
        ozet["hata"] += int(kayit["tahmin"] != kayit["gercek"])

    for grup, ozet in grup_ozetleri.items():
        olumlu_oran = guvenli_oran(ozet["olumlu"], ozet["toplam"])
        hata_orani = guvenli_oran(ozet["hata"], ozet["toplam"])
        print(f"{grup}: olumlu={olumlu_oran:.2f}, hata={hata_orani:.2f}")

    # Çıktı: A: olumlu=0.67, hata=0.33
    # Çıktı: B: olumlu=0.33, hata=0.00

ornek_kayitlar = [
    {"grup": "A", "tahmin": 1, "gercek": 1},
    {"grup": "A", "tahmin": 1, "gercek": 0},
    {"grup": "A", "tahmin": 0, "gercek": 0},
    {"grup": "B", "tahmin": 1, "gercek": 1},
    {"grup": "B", "tahmin": 0, "gercek": 0},
    {"grup": "B", "tahmin": 0, "gercek": 0},
]
adillik_raporu_uret(ornek_kayitlar)