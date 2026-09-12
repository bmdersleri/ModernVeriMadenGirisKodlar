# Dogru: gurultu noktalarini analiz disi tut veya ayri raporla
gurultusuzVeri = veriCercevesi[veriCercevesi["dbscan_etiket"] != -1]
ortalamaDegerler = gurultusuzVeri.groupby("dbscan_etiket").mean()
print(
    "Gurultu nokta sayisi (ayri raporlandi):",
    (veriCercevesi["dbscan_etiket"] == -1).sum(),
)