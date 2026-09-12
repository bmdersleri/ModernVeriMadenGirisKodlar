# Yanlis: once tum veri olceklenip kodlaniyor, SONRA ayriliyor -> veri sizintisi
olcekliVeri = StandardScaler().fit_transform(ozellikler)
egitimX, testX, egitimY, testY = train_test_split(
    olcekliVeri, hedefDegisken, test_size=0.3
)