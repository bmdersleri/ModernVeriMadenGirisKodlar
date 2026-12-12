# Ürün adlarındaki yazım farkları düzeltilir.
# Boş satış değerleri silinmez, sıfırla da doldurulmaz; bayrak sütunuyla işaretlenir.
# Temizlenen veri analiz için ayrı değişkende saklanır.

hamVeri = pd.DataFrame({
    "urun": ["kahve", " Kahve ", "Sandvic"],
    "satis_adedi": [80, None, 35]
})

temizVeri = hamVeri.copy()
temizVeri["urun"] = temizVeri["urun"].str.strip().str.title()
temizVeri["satis_eksik"] = temizVeri["satis_adedi"].isna()

print(temizVeri)

# Çıktı:
#       urun  satis_adedi  satis_eksik
# 0    Kahve         80.0        False
# 1    Kahve          NaN         True
# 2  Sandvic         35.0        False