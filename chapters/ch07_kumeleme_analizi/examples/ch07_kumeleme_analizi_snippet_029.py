# Parça: veriCercevesi, dbscan_etiket sütunu eklenmiş sayısal bir tablodur.
# Doğru: gürültü noktalarını analiz dışı tut veya ayrı raporla
gurultusuzVeri = veriCercevesi[veriCercevesi["dbscan_etiket"] != -1]
ortalamaDegerler = gurultusuzVeri.groupby("dbscan_etiket").mean()
print(
    "Gürültü nokta sayısı (ayrı raporlandı):",
    (veriCercevesi["dbscan_etiket"] == -1).sum(),
)