# Parça: telcoVerisi, Telco Churn segmentasyonu örneğindeki tablodur.
# Doğru: kategorik değişkenleri önce one-hot kodla
from sklearn.preprocessing import OneHotEncoder
kodlayici = OneHotEncoder()
kodlanmisContract = kodlayici.fit_transform(telcoVerisi[["Contract"]])