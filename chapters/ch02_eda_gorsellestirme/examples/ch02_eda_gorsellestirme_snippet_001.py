# Parça: 01_veri_kumesini_tanima.py içindeki ogrenci_verisi ile çalışır.
# Hatalı: Boş sonuç olasılığı denetlenmez.
basarili_ogrenciler = ogrenci_verisi[ogrenci_verisi["sinav_notu"] > 100]

# Doğru: Sonuç sayısı kontrol edilir.
basarili_ogrenciler = ogrenci_verisi[ogrenci_verisi["sinav_notu"] > 100]
if basarili_ogrenciler.empty:
    print("Bu koşulu sağlayan öğrenci yoktur.")

# Çıktı: Bu koşulu sağlayan öğrenci yoktur.