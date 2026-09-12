# Hatalı: Türkçe karakterler siliniyor.
# Sorun, karakter aralığının eksik olmasıdır.
# Çözüm, Türkçe karakterleri desene eklemektir.
temiz_metin = re.sub(r"[^a-z\s]", " ", "bağlantı kötü")
# Çıktı: 'ba lant kötü'