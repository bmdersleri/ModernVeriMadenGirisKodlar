# Dogru yorum: Gini bir impurity olcusudur, dogruluk metrigi degildir
gini_degeri = gini_hesapla([40, 60])
print(
    f"Dugum saflik seviyesi (impurity): {gini_degeri:.3f} (0=saf, 0.5=maksimum karisik)"
)
dogruluk = accuracy_score(y_test, karar_agaci.predict(X_test))
print(f"Model basari orani: %{dogruluk * 100:.1f}")