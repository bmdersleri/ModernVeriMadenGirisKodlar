# ChapterMiniApp.python — Bölüm kavramlarını birleştiren uçtan uca mini uygulama
import time
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules


class PazarSepetiAnalizcisi:
    # İşlem verisini alır, iki algoritmayı karşılaştırır ve en anlamlı kuralı bulur.

    def __init__(self, islemListesi, minimumDestek=0.2, minimumGuven=0.5):
        self.islemListesi = islemListesi
        self.minimumDestek = minimumDestek
        self.minimumGuven = minimumGuven
        self.islemMatrisi = None

    def matrisiHazirla(self):
        # Ham işlem listesini one-hot kodlanmış matrise dönüştürür.
        kodlayici = TransactionEncoder()
        kodlanmisDizi = kodlayici.fit(self.islemListesi).transform(self.islemListesi)
        self.islemMatrisi = pd.DataFrame(kodlanmisDizi, columns=kodlayici.columns_)
        return self.islemMatrisi

    def algoritmalariKarsilastir(self):
        # Apriori ve FP-Growth'un çalışma süresini ve sonuç eşitliğini raporlar.
        baslangic = time.perf_counter()
        aprioriSonuc = apriori(
            self.islemMatrisi, min_support=self.minimumDestek, use_colnames=True
        )
        aprioriSuresi = time.perf_counter() - baslangic

        baslangic = time.perf_counter()
        fpGrowthSonuc = fpgrowth(
            self.islemMatrisi, min_support=self.minimumDestek, use_colnames=True
        )
        fpGrowthSuresi = time.perf_counter() - baslangic

        aprioriKumeleri = set(frozenset(k) for k in aprioriSonuc["itemsets"])
        fpGrowthKumeleri = set(frozenset(k) for k in fpGrowthSonuc["itemsets"])

        return {
            "apriori_suresi": aprioriSuresi,
            "fp_growth_suresi": fpGrowthSuresi,
            "sonuclar_esit_mi": aprioriKumeleri == fpGrowthKumeleri,
            "sik_kumeler": fpGrowthSonuc,
        }

    def enAnlamliKuraliBul(self, sikKumeler):
        # Güven eşiğini geçen kurallar arasından kaldırağı en yüksek olanı seçer.
        kurallar = association_rules(
            sikKumeler,
            metric="confidence",
            min_threshold=self.minimumGuven,
            num_itemsets=len(self.islemListesi),
        )
        anlamliKurallar = kurallar[kurallar["lift"] > 1.0]
        if anlamliKurallar.empty:
            return None
        return anlamliKurallar.sort_values("lift", ascending=False).iloc[0]


def main():
    # Bölümdeki sentetik market sepeti verisini yeniden kullanıyoruz.
    islemListesi = [
        ["ekmek", "sut", "yumurta"],
        ["ekmek", "tereyagi"],
        ["sut", "yumurta", "peynir"],
        ["ekmek", "sut", "tereyagi", "yumurta"],
        ["peynir", "yumurta"],
        ["ekmek", "sut"],
        ["ekmek", "tereyagi", "recel"],
        ["sut", "yumurta"],
        ["ekmek", "sut", "yumurta", "peynir"],
        ["tereyagi", "recel"],
    ]

    analizci = PazarSepetiAnalizcisi(islemListesi, minimumDestek=0.2, minimumGuven=0.5)
    analizci.matrisiHazirla()
    karsilastirmaSonucu = analizci.algoritmalariKarsilastir()

    print(f"Apriori süresi: {karsilastirmaSonucu['apriori_suresi'] * 1000:.3f} ms")
    print(f"FP-Growth süresi: {karsilastirmaSonucu['fp_growth_suresi'] * 1000:.3f} ms")
    print(f"Sonuçlar eşit mi: {karsilastirmaSonucu['sonuclar_esit_mi']}")

    enAnlamliKural = analizci.enAnlamliKuraliBul(karsilastirmaSonucu["sik_kumeler"])
    if enAnlamliKural is not None:
        print(
            f"En anlamlı kural: {enAnlamliKural['antecedents']} -> "
            f"{enAnlamliKural['consequents']} (lift={enAnlamliKural['lift']:.3f})"
        )


if __name__ == "__main__":
    main()
# Çıktı (örnek):
# Apriori süresi: 1.655 ms
# FP-Growth süresi: 0.750 ms
# Sonuçlar eşit mi: True
# En anlamlı kural: frozenset({'recel'}) -> frozenset({'tereyagi'}) (lift=2.500)