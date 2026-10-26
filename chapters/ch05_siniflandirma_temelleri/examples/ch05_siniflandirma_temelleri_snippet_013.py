# Parça: Gini ve Entropi Karşılaştırması kodundaki gini_hesapla'yı kullanır.
# Yanlış yorum: "Gini 0.48 olduğu için model %48 başarılı" sonucunu çıkarmak
gini_degeri = gini_hesapla([40, 60])
print(f"Model başarı oranı: %{gini_degeri * 100}")  # KAVRAMSAL HATA