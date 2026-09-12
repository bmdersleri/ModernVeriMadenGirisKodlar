# Yanlis: tum veri once dolduruluyor, sonra ayriliyor -> veri sizintisi
tumVeri["aylikFatura"] = tumVeri["aylikFatura"].fillna(tumVeri["aylikFatura"].mean())
egitim, test = train_test_split(tumVeri, test_size=0.2)