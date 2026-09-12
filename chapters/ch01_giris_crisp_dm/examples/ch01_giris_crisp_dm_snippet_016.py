# Sütun veri türleri ve bellek kullanımı kontrol edilir.
# Yanlış türde bir sütun (ör. tarihin metin olarak kalması) burada fark edilir.

print(kafeVerisi.dtypes)
print("Bellek kullanımı (bayt):")
print(kafeVerisi.memory_usage(deep=True).sum())

# Çıktı:
# tarih sütunu datetime64[ns], satis_adedi int64 olarak görünür.
# stok_tukendi ve sinav_haftasi sütunları bool türündedir.