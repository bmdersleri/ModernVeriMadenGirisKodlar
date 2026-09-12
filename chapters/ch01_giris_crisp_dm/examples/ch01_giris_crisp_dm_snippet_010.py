# Veri kümesinin küçük bir örneği oluşturulur.
# Bilgi türleri ve eksik değerler ayrı ayrı incelenir.
# Gözlem birimi açıklama satırında belirtilir.

kafeVerisi = pd.DataFrame({
    "tarih": ["2026-03-02", "2026-03-03", "2026-03-04"],
    "urun": ["Kahve", "Kahve", "Sandvic"],
    "satis_adedi": [95, 88, None],
    "stok_tukendi": [False, True, False]
})

print(kafeVerisi.info())
print(kafeVerisi.isna().sum())

# Çıktı:
# satis_adedi sütununda 1 eksik değer vardır.
# stok_tukendi sütunu bool türündedir.