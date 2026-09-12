# Yanlış: pos_label belirtilmeden churn=0 kodlanmışsa yanlış sınıf ölçülür
kesinlikDegeri = precision_score(yTest, tahminEtiketleri)