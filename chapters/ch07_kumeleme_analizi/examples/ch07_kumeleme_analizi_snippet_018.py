# Yanlis: standartlastirma olmadan eps secimi anlamsizdir
dbscanModeli = DBSCAN(eps=0.3, min_samples=5)
dbscanModeli.fit(hamVeri)  # ozellikler farkli olceklerde