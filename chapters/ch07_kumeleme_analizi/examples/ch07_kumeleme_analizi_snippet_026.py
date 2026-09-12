# Yanlis: -1 etiketini normal bir kume numarasi gibi ortalamaya dahil etmek
ortalamaDegerler = veriCercevesi.groupby("dbscan_etiket").mean()
# -1 grubu, birbiriyle alakasiz gurultu noktalarinin ortalamasidir, anlamsizdir