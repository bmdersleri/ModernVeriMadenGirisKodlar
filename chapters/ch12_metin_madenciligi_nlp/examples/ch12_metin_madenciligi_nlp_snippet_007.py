import re

# Hatalı: [a-z] aralığı Türkçe harfleri (ğ, ı, ö ...) kapsamaz.
temiz_metin = re.sub(r"[^a-z\s]", " ", "bağlantı kötü")
print(repr(temiz_metin))
# Çıktı: 'ba lant  k t '