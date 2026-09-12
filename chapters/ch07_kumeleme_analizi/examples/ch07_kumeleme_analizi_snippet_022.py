# Yanlis: string kategorik degiskenler dogrudan KMeans'e verilemez
kumeleme = KMeans(n_clusters=3)
kumeleme.fit(telcoVerisi[["Contract", "MonthlyCharges"]])  # hata firlatir