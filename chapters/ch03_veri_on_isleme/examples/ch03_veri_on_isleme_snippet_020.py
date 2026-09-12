# Dogru: once ayir, olcekleme/kodlama SONRA ve sadece egitim verisiyle ogrenilir
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, hedefDegisken, test_size=0.3, random_state=42, stratify=hedefDegisken
)
scaler = StandardScaler().fit(egitimX)  # sadece egitimden ogrenir