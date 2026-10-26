# Parça: Naive Bayes Sınıflandırma kodunun değişkenlerini kullanır.
# Doğru: olasılığı bir risk skoru/sıralama aracı olarak kullanmak, mutlak
# doğru kabul etmemek
sonsal = naive_bayes_modeli.predict_proba(ilk_ornek)
print(
    f"Ayrılma riski skoru: {sonsal[0][1]:.2f} "
    "(skora göre sıralanan takip listesinde kullanılabilir)"
)