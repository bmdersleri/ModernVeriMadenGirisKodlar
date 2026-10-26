# Parça: telcoVerisi, Telco Churn segmentasyonu örneğindeki tablodur.
# Yanlış: metin tipindeki kategorik değişkenler doğrudan KMeans'e verilemez
kumeleme = KMeans(n_clusters=3)
kumeleme.fit(telcoVerisi[["Contract", "MonthlyCharges"]])  # hata fırlatır