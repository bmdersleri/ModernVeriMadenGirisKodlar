# Doğru: önce ayır, ölçekleme/kodlama SONRA ve yalnızca eğitim verisiyle öğrenilir
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, hedefDegisken, test_size=0.3, random_state=42, stratify=hedefDegisken
)
scaler = StandardScaler().fit(egitimX)  # yalnızca eğitimden öğrenir