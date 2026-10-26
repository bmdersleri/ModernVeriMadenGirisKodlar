# Doğru: dengesiz veride recall/F1 gibi ek metrikler de kontrol edilmeli
if accuracy_score(yTest, tahmin) > 0.90 and recall_score(yTest, tahmin) > 0.60:
    print("Model üretime hazır")