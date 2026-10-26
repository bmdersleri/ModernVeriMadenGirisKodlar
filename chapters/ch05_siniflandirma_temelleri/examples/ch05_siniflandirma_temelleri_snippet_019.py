import numpy as np
from sklearn.naive_bayes import GaussianNB

# Yanlış: kategorik öznitelik (sozlesme_tipi: 0=aylık, 1=yıllık, 2=iki yıllık)
# için GaussianNB kullanmak
oznitelik_matrisi_kategorik = np.array([[0], [1], [2], [0], [1]])
model = GaussianNB()
model.fit(
    oznitelik_matrisi_kategorik, [0, 1, 1, 0, 1]
)  # Normal dağılım varsayımı kategori kodlarına uymaz