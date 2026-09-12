# Doğru: Türkçe karakterler korunur.
# Böylece kelime anlamı zarar görmez.
# Desen Unicode gereksinimine göre genişletilmiştir.
temiz_metin = re.sub(r"[^a-zçğıöşü\s]", " ", "bağlantı kötü")
# Çıktı: 'bağlantı kötü'