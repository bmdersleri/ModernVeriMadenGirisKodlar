# Yanlis yorum: bagimsizlik varsayimi ihlal edildiginde olasilik degerleri
# "asiri" (0.99, 0.01) cikabilir
# bu degerler dogrudan gercek olasilik gibi rapor edilirse yanlis kararlar verilebilir
sonsal = naive_bayes_modeli.predict_proba(ilk_ornek)
print(f"Musteri %99 kesinlikle ayrilacak")  # ASIRI GUVEN HATASI