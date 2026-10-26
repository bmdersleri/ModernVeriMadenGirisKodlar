# market_basket_islem_verisi.py — Blok 1: Sentetik market sepeti işlem verisi
# Her alt liste bir müşterinin tek bir ziyarette satın aldığı ürünleri temsil eder.
# Veri, öğretim amaçlı elle kurgulanmıştır (kitabın Telco Churn veri setiyle
# ilgisi yoktur). Sonraki bloklar listeyi bu dosyadan içe aktarır.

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

if __name__ == "__main__":
    # Toplam işlem sayısı ileride destek hesaplarında payda olarak kullanılacak.
    toplamIslemSayisi = len(islemListesi)
    print(f"Toplam işlem sayısı: {toplamIslemSayisi}")
    # Çıktı: Toplam işlem sayısı: 18