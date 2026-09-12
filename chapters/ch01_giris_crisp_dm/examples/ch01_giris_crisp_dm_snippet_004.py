# Ürün adlarındaki yazım farkları düzeltilir.
# Boş satış değerleri tespit edilir.
# Temizlenen veri analiz için ayrı değişkende saklanır.

hamVeri = pd.DataFrame({
    "urun": ["kahve", " Kahve ", "Sandvic"],
    "satis_adedi": [80, None, 35]
})

temizVeri = hamVeri.copy()
temizVeri["urun"] = temizVeri["urun"].str.strip().str.title()
temizVeri["satis_adedi"] = temizVeri["satis_adedi"].fillna(0)

print(temizVeri)

# Çıktı:
#       urun  satis_adedi
# 0    Kahve         80.0
# 1    Kahve          0.0
# 2  Sandvic         35.0