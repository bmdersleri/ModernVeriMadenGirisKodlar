# Dogru: kategorik degiskenleri once one-hot kodla
from sklearn.preprocessing import OneHotEncoder
kodlayici = OneHotEncoder()
kodlanmisContract = kodlayici.fit_transform(telcoVerisi[["Contract"]])