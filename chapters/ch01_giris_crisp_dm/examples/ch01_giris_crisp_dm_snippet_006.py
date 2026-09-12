# Doğru: Eksik değerler önce işaretlenir.
# İnceleme sonucu uygun yöntem seçilir.
# Eksik kayıt rapora ayrıca yazılır.

eksikKayitlar = hamVeri[hamVeri["satis_adedi"].isna()]
print("Eksik kayıt sayısı:", len(eksikKayitlar))

# Çıktı:
# Eksik kayıt sayısı: 1