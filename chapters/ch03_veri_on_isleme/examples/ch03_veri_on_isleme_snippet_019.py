# Yanlış: önce tüm veri ölçeklenip kodlanıyor, SONRA ayrılıyor -> veri sızıntısı
olcekliVeri = StandardScaler().fit_transform(ozellikler)
egitimX, testX, egitimY, testY = train_test_split(
    olcekliVeri, hedefDegisken, test_size=0.3
)