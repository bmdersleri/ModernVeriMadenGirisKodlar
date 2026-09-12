import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

np.random.seed(23)
ornek_sayisi = 220
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)
churn_etiketi = (
    (sozlesme_suresi < 15).astype(int) + (sikayet_sayisi >= 3).astype(int) >= 1
).astype(int)
oznitelik_matrisi = np.column_stack([sozlesme_suresi, sikayet_sayisi]).astype(float)

X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.3, random_state=23
)

# GaussianNB, surekli oznitelikler icin her sinifta normal dagilim varsayar
naive_bayes_modeli = GaussianNB()
naive_bayes_modeli.fit(X_egitim, y_egitim)

tahmin_sonuclari = naive_bayes_modeli.predict(X_test)
dogruluk_orani = accuracy_score(y_test, tahmin_sonuclari)

# Ilk test ornegi icin sinif oncul ve sonsal olasiliklarini inceliyoruz
ilk_ornek = X_test[0:1]
sonsal_olasiliklar = naive_bayes_modeli.predict_proba(ilk_ornek)

print(f"Test dogruluk orani: {dogruluk_orani:.3f}")
print(f"Sinif oncul olasiliklari (kalan, ayrilan): {naive_bayes_modeli.class_prior_}")
print(f"Ilk ornek icin sonsal olasiliklar (kalan, ayrilan): {sonsal_olasiliklar[0]}")
# Çıktı: Test dogruluk orani: 0.909
# Çıktı: Sinif oncul olasiliklari (kalan, ayrilan): [0.383 0.617]
# Çıktı: Ilk ornek icin sonsal olasiliklar (kalan, ayrilan): [0.815 0.185]