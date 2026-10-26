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

# GaussianNB, sayısal öznitelikler için her sınıfta normal dağılım varsayar
naive_bayes_modeli = GaussianNB()
naive_bayes_modeli.fit(X_egitim, y_egitim)

tahmin_sonuclari = naive_bayes_modeli.predict(X_test)
dogruluk_orani = accuracy_score(y_test, tahmin_sonuclari)

# İlk test örneği için sınıf öncül ve sonsal olasılıklarını inceliyoruz
ilk_ornek = X_test[0:1]
sonsal_olasiliklar = naive_bayes_modeli.predict_proba(ilk_ornek)

oncul = naive_bayes_modeli.class_prior_.round(3)
print(f"Test doğruluk oranı: {dogruluk_orani:.3f}")
print(f"Sınıf öncül olasılıkları (kalan, ayrılan): {oncul}")
print(f"İlk örnek: {ilk_ornek[0]} (sözleşme süresi, şikâyet sayısı)")
print(f"İlk örnek için sonsal (kalan, ayrılan): {sonsal_olasiliklar[0].round(3)}")
# Çıktı: Test doğruluk oranı: 0.909
# Çıktı: Sınıf öncül olasılıkları (kalan, ayrılan): [0.383 0.617]
# Çıktı: İlk örnek: [18.  1.] (sözleşme süresi, şikâyet sayısı)
# Çıktı: İlk örnek için sonsal (kalan, ayrılan): [0.815 0.185]