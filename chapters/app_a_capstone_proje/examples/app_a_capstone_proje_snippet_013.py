# Önce eğitim ve test verisi ayrılır.
# Dönüşüm yalnızca eğitim verisinde öğrenilir.
# Test verisi aynı dönüşümle yalnızca dönüştürülür.
olceklendirici.fit(egitim_verisi)
test_donusturulmus = olceklendirici.transform(test_verisi)