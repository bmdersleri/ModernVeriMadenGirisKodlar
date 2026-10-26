# Sütun veri türleri ve bellek kullanımı kontrol edilir.
# Yanlış türde bir sütun (ör. tarihin metin olarak kalması) burada fark edilir.

print(kafeVerisi.dtypes)
print("Bellek kullanımı (bayt):")
print(kafeVerisi.memory_usage(deep=True).sum())