# Parça: Naive Bayes Sınıflandırma kodunun değişkenlerini kullanır.
# Yanlış yorum: bağımsızlık varsayımı ihlal edildiğinde olasılıklar aşırı
# (0.99, 0.01) çıkabilir; bunlar gerçek olasılık gibi rapor edilirse yanlış
# kararlar verilebilir
sonsal = naive_bayes_modeli.predict_proba(ilk_ornek)
print("Müşteri %99 kesinlikle ayrılacak")  # AŞIRI GÜVEN HATASI