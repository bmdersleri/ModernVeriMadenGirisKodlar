# Yanlış: tüm veri önce dolduruluyor, sonra ayrılıyor -> veri sızıntısı
tumVeri["aylikFatura"] = tumVeri["aylikFatura"].fillna(tumVeri["aylikFatura"].mean())
egitim, test = train_test_split(tumVeri, test_size=0.2, random_state=42)