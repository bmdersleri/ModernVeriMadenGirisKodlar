# Yanlis: kategorik oznitelik (sozlesme_tipi: 0=aylik, 1=yillik, 2=iki_yillik)
# icin GaussianNB kullanmak
oznitelik_matrisi_kategorik = np.array([[0], [1], [2], [0], [1]])
model = GaussianNB()
model.fit(
    oznitelik_matrisi_kategorik, [0, 1, 1, 0, 1]
)  # Normal dagilim varsayimi kategorik veriye uymaz