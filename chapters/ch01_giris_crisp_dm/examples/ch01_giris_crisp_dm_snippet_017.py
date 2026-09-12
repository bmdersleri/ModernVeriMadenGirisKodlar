# Yanlış: Gelecekte oluşan aylık toplamı geçmiş tahmine eklemek veri sızıntısıdır.
# Bu değer tahmin anında bilinmez.
# Doğru yaklaşım yalnızca mevcut tarihli alanları kullanmaktır.

gunlukKayit = {"gun": "2026-03-02", "sicaklik": 12, "ay_sonu_israfi": 90}
yanlisGirdiler = ["sicaklik", "ay_sonu_israfi"]
dogruGirdiler = ["sicaklik"]

print("Doğru tahmin girdileri:", dogruGirdiler)

# Çıktı:
# Doğru tahmin girdileri: ['sicaklik']