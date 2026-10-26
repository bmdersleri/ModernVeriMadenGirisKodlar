# Doğru: Tarih sütunu zaman türüne dönüştürülür.
# Hafta günü yeni bir özellik olarak elde edilir.
# Dönüşüm sonucu kontrol edilir.

kafeVerisi["tarih"] = pd.to_datetime(kafeVerisi["tarih"])
gunAdlari = ["Pazartesi", "Salı", "Çarşamba", "Perşembe",
             "Cuma", "Cumartesi", "Pazar"]
gunNumarasi = kafeVerisi["tarih"].dt.day_of_week
kafeVerisi["hafta_gunu"] = gunNumarasi.map(dict(enumerate(gunAdlari)))
print(kafeVerisi[["tarih", "hafta_gunu"]])

# Çıktı:
#        tarih hafta_gunu
# 0 2026-03-02  Pazartesi
# 1 2026-03-03       Salı
# 2 2026-03-04   Çarşamba