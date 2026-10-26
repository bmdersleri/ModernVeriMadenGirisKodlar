# Yanlış: etiketler "Evet"/"Hayır" ise varsayılan pos_label=1 bulunamaz
# ve ValueError oluşur; churn=0 diye kodlanmışsa yanlış sınıf ölçülür
kesinlikDegeri = precision_score(yTestMetin, tahminMetin)