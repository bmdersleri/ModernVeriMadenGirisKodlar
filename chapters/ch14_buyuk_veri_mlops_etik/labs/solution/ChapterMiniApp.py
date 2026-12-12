# File: ChapterMiniApp.py
from dataclasses import dataclass
from statistics import mean
from datetime import datetime, timezone

# Uygulama yalnızca gerekli müşteri alanlarını kullanır.
# Her tahmin model sürümüyle birlikte kaydedilir.
# Kayma ve adillik sonuçları insan incelemesi için raporlanır.

@dataclass
class Musteri:
    musteri_kodu: str
    aylik_ucret: float
    grup: str

class ChurnIzlemeSistemi:
    def __init__(self, model_surumu: str, kayma_esigi: float):
        self.model_surumu = model_surumu
        self.kayma_esigi = kayma_esigi
        self.tahmin_kayitlari = []

    def tahmin_ekle(self, musteri: Musteri, olasilik: float, gercek: int) -> None:
        # Karar eşiği: Ek A'da eğitim OOF olasılıklarıyla seçilen 0.20.
        tahmin = int(olasilik >= 0.20)
        self.tahmin_kayitlari.append({
            "grup": musteri.grup,
            "tahmin": tahmin,
            "gercek": gercek,
            "zaman": datetime.now(timezone.utc).isoformat(),
        })
        print(f"{musteri.musteri_kodu}: tahmin={tahmin}, sürüm={self.model_surumu}")

    def kayma_kontrolu(self, referans_ucretler, guncel_ucretler) -> bool:
        fark = abs(mean(referans_ucretler) - mean(guncel_ucretler))
        print(f"Kayma farkı: {fark:.2f}")
        return fark > self.kayma_esigi

    def adillik_kontrolu(self) -> None:
        # Gruplar kayıtlardan türetilir ve sıralanır; küme sırası çalıştırmadan
        # çalıştırmaya değişebileceği için çıktı sırası sorted() ile sabitlenir.
        for grup in sorted({k["grup"] for k in self.tahmin_kayitlari}):
            grup_kayitlari = [k for k in self.tahmin_kayitlari if k["grup"] == grup]
            hata = sum(k["tahmin"] != k["gercek"] for k in grup_kayitlari)
            olumlu = sum(k["tahmin"] == 1 for k in grup_kayitlari)
            print(
                f"Grup {grup}: olumlu={olumlu / len(grup_kayitlari):.2f}, "
                f"hata={hata / len(grup_kayitlari):.2f}"
            )

def main() -> None:
    sistem = ChurnIzlemeSistemi("churn-logreg-1.2.0", kayma_esigi=8.0)
    sistem.tahmin_ekle(Musteri("M-1042", 79.9, "A"), 0.78, 1)
    sistem.tahmin_ekle(Musteri("M-2077", 54.0, "B"), 0.12, 0)

    kayma_var = sistem.kayma_kontrolu([45, 51, 54], [65, 71, 78])
    sistem.adillik_kontrolu()

    if kayma_var:
        print("Karar: Model insan incelemesine gönderildi.")
    else:
        print("Karar: İzleme sürdürülüyor.")

    # Çıktı: Kayma farkı: 21.33
    # Çıktı: Karar: Model insan incelemesine gönderildi.

if __name__ == "__main__":
    main()