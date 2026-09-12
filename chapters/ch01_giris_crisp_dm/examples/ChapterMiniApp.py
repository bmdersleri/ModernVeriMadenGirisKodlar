# File: ChapterMiniApp.python
# Bu sınıf sentetik kafe verisini analiz eder.
# İş hedefi ve veri kalitesi aynı raporda sunulur.
# Program Python 3.12 ve pandas ile çalışır.

import pandas as pd


class KafeTalepAnalizi:
    def __init__(self):
        self.isHedefi = "Sandviç israfını azaltmak"
        self.veri = pd.DataFrame({
            "gun": ["Pazartesi", "Salı", "Çarşamba", "Perşembe"],
            "urun": ["Sandviç", "Sandviç", "Sandviç", "Sandviç"],
            "satis_adedi": [38, 44, 29, 47],
            "stok_tukendi": [False, False, False, True],
            "sinav_haftasi": [False, True, False, True]
        })

    def veriKalitesiniKontrolEt(self):
        return self.veri.isna().sum().sum()

    def sinavHaftasiOzetiniUret(self):
        return self.veri.groupby("sinav_haftasi")["satis_adedi"].mean()

    def raporYazdir(self):
        print("İş hedefi:", self.isHedefi)
        print("Eksik değer sayısı:", self.veriKalitesiniKontrolEt())
        print("Sınav haftası satış özeti:")
        print(self.sinavHaftasiOzetiniUret())
        print("Stok tükenmesi olan günler:")
        print(self.veri[self.veri["stok_tukendi"]][["gun", "satis_adedi"]])


if __name__ == "__main__":
    analiz = KafeTalepAnalizi()
    analiz.raporYazdir()

# Çıktı:
# İş hedefi: Sandviç israfını azaltmak
# Eksik değer sayısı: 0
# Sınav haftası satış özeti ve stok tükenen gün listelenir.