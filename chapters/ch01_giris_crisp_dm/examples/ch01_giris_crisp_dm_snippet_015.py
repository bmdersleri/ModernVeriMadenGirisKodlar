# Sınav haftası ve normal hafta satışları karşılaştırılır.
# Sonuç yalnızca ilk bulgu olarak yorumlanır.
# Stok tükenmesi olan kayıt ayrıca görünür tutulur.

ortalamaSatislar = (
    kafeVerisi.groupby("sinav_haftasi")["satis_adedi"]
    .mean()
    .rename("ortalama_satis")
)

stokSorunlari = kafeVerisi[kafeVerisi["stok_tukendi"]]
print(ortalamaSatislar)
print(stokSorunlari[["tarih", "urun", "satis_adedi"]])

# Çıktı:
# Sınav haftası için ortalama satış değeri gösterilir.
# Stok tükenen Kahve kaydı ayrıca listelenir.