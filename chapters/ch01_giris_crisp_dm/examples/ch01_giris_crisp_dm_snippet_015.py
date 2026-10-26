# Sınav haftası ve normal hafta satışları karşılaştırılır.
# Sonuç yalnızca ilk bulgu olarak yorumlanır.
# Stok tükenmesi olan kayıt ayrıca görünür tutulur.

ortalamaSatislar = (
    kafeVerisi.groupby(["urun", "sinav_haftasi"])["satis_adedi"]
    .mean()
    .rename("ortalama_satis")
)

stokSorunlari = kafeVerisi[kafeVerisi["stok_tukendi"]]
print(ortalamaSatislar)
print(stokSorunlari[["tarih", "urun", "satis_adedi"]])