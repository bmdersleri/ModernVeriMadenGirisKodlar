# Yanlış: Eksik kayıt ile sıfır satış eşit kabul edilir.
# Bu işlem ortalamayı yapay olarak düşürür.
# Önce eksikliğin nedeni araştırılmalıdır.

sifirliVeri = hamVeri.copy()
sifirliVeri["satis_adedi"] = sifirliVeri["satis_adedi"].fillna(0)

print("Eksik 0 sayılınca ortalama:", round(sifirliVeri["satis_adedi"].mean(), 2))
print("Eksik atlanınca ortalama:", hamVeri["satis_adedi"].mean())

# Çıktı:
# Eksik 0 sayılınca ortalama: 38.33
# Eksik atlanınca ortalama: 57.5