# Yanlış: sadece accuracy'e bakarak modeli üretime almak
if accuracy_score(yTest, tahmin) > 0.90:
    print("Model üretime hazır")