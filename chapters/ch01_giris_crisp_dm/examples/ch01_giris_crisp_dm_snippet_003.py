# Doğru: Birden fazla günün verisi birlikte değerlendirilir.
# Ortalama tek başına değil, bağlam değişkenleriyle yorumlanır.
# Sınav haftası her ürün için ayrı bir grup olarak incelenir.

sinavOrtalamasi = (
    satisKayitlari.groupby(["urun", "sinav_haftasi"])["satis_adedi"].mean()
)
print(sinavOrtalamasi)

# Çıktı:
# urun     sinav_haftasi
# Kahve    False             85.0
#          True             110.0
# Sandvic  False             42.0
#          True              31.0
# Name: satis_adedi, dtype: float64