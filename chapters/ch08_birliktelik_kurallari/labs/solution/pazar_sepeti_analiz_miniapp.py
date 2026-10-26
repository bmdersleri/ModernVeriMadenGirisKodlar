# pazar_sepeti_analiz_miniapp.py — Bölüm kavramlarını birleştiren uçtan uca uygulama
import time

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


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
        # Güven eşiğini geçen kurallar arasından lift'i en yüksek olanı seçer;
        # eşit lift'te güveni yüksek olan kural öne geçer.
        kurallar = association_rules(
            sikKumeler, metric="confidence", min_threshold=self.minimumGuven
        )
        anlamliKurallar = kurallar[kurallar["lift"] > 1.0]
        if anlamliKurallar.empty:
            return None
        return anlamliKurallar.sort_values(
            ["lift", "confidence"], ascending=False
        ).iloc[0]


def main():
    # Bölümdeki 18 fişlik sentetik market sepeti verisi (Blok 1 ile aynı).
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
        ["ekmek", "tereyagi", "sut"],
        ["yumurta", "peynir", "sut"],
        ["ekmek", "sut", "yumurta"],
        ["ekmek", "recel"],
        ["sut", "peynir"],
        ["ekmek", "sut", "yumurta", "tereyagi"],
        ["yumurta", "sut"],
        ["ekmek", "tereyagi"],
    ]

    analizci = PazarSepetiAnalizcisi(islemListesi, minimumDestek=0.2, minimumGuven=0.5)
    analizci.matrisiHazirla()
    karsilastirmaSonucu = analizci.algoritmalariKarsilastir()

    print(f"Apriori süresi: {karsilastirmaSonucu['apriori_suresi'] * 1000:.3f} ms")
    print(f"FP-Growth süresi: {karsilastirmaSonucu['fp_growth_suresi'] * 1000:.3f} ms")
    print(f"Sonuçlar eşit mi: {karsilastirmaSonucu['sonuclar_esit_mi']}")

    enAnlamliKural = analizci.enAnlamliKuraliBul(karsilastirmaSonucu["sik_kumeler"])
    if enAnlamliKural is not None:
        # frozenset öğeleri kararlı bir çıktı için alfabetik sırayla yazılır.
        oncul = ", ".join(sorted(enAnlamliKural["antecedents"]))
        sonuc = ", ".join(sorted(enAnlamliKural["consequents"]))
        print(
            f"En anlamlı kural: {oncul} -> {sonuc} "
            f"(güven={enAnlamliKural['confidence']:.3f}, "
            f"lift={enAnlamliKural['lift']:.3f})"
        )


if __name__ == "__main__":
    main()
# Çıktı (örnek; süreler donanıma göre değişir):
# Apriori süresi: 1.650 ms
# FP-Growth süresi: 0.649 ms
# Sonuçlar eşit mi: True
# En anlamlı kural: ekmek, yumurta -> sut (güven=1.000, lift=1.500)