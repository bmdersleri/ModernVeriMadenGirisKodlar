# Doğru: Tarih sütunu zaman türüne dönüştürülür.
# Hafta günü yeni bir özellik olarak elde edilir.
# Dönüşüm sonucu kontrol edilir.

kafeVerisi["tarih"] = pd.to_datetime(kafeVerisi["tarih"])
kafeVerisi["hafta_gunu"] = kafeVerisi["tarih"].dt.day_name()
print(kafeVerisi[["tarih", "hafta_gunu"]])

# Çıktı:
# Tarih ve hafta günü birlikte listelenir.