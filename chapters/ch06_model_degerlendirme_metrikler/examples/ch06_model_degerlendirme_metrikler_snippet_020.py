# Yanlış: roc_curve, 0/1 sınıf etiketleriyle çağrılmış — eğri anlamsızlaşır
fprDegerleri, tprDegerleri, _ = roc_curve(yTest, model.predict(xTest))