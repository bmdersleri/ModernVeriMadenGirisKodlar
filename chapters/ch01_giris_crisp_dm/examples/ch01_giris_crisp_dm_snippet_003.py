# Doğru: Birden fazla günün verisi birlikte değerlendirilir.
# Ortalama tek başına değil, bağlam değişkenleriyle yorumlanır.
# Sınav haftası ayrı bir grup olarak incelenir.

sinavOrtalamasi = satisKayitlari.groupby("sinav_haftasi")["satis_adedi"].mean()
print(sinavOrtalamasi)

# Çıktı:
# sinav_haftasi
# False    63.5
# True     70.5