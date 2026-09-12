# Dogru: olasiligi bir risk skoru/siralama araci olarak kullanmak, mutlak
# dogru kabul etmemek
sonsal = naive_bayes_modeli.predict_proba(ilk_ornek)
print(
    f"Ayrilma riski skoru: {sonsal[0][1]:.2f} "
    f"(yuksek oncelikli takip listesine alinabilir)"
)