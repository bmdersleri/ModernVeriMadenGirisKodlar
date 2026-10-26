import re

# Doğru: Türkçe küçük harfler desene eklenmiştir.
temiz_metin = re.sub(r"[^a-zçğıöşü\s]", " ", "bağlantı kötü")
print(repr(temiz_metin))
# Çıktı: 'bağlantı kötü'