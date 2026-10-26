# Parça: veriCercevesi, dbscan_etiket sütunu eklenmiş sayısal bir tablodur.
# Yanlış: -1 etiketini normal bir küme numarası gibi ortalamaya dahil etmek
ortalamaDegerler = veriCercevesi.groupby("dbscan_etiket").mean()
# -1 grubu, birbiriyle ilgisiz gürültü noktalarının ortalamasıdır, anlamsızdır