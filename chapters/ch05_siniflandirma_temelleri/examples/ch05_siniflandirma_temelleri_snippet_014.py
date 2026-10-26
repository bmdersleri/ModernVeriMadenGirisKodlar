# Parça: ilk iki kodun değişkenlerini (gini_hesapla, karar_agaci) kullanır.
# Doğru yorum: Gini bir karışıklık (impurity) ölçüsüdür, doğruluk metriği değildir
gini_degeri = gini_hesapla([40, 60])
print(
    f"Düğüm karışıklığı (impurity): {gini_degeri:.3f} (0=saf, 0.5=en karışık)"
)
dogruluk = accuracy_score(y_test, karar_agaci.predict(X_test))
print(f"Model başarı oranı: %{dogruluk * 100:.1f}")