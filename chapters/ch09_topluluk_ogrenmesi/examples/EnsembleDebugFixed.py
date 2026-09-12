from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

ozellikler, etiketler = make_classification(n_samples=400, n_features=8, random_state=5)

# test_size 0 ile 1 arasında geçerli bir oran olmalı
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, etiketler, test_size=0.25, random_state=5
)

# bootstrap açık bırakıldı ki oob_score anlamlı olsun; max_features doğru yazıldı
ormanModeli = RandomForestClassifier(
    n_estimators=100,
    bootstrap=True,
    oob_score=True,
    max_features="sqrt",
    random_state=5
)

# Önce fit() çağrılıyor, sonra öznitelik önemine erişiliyor
ormanModeli.fit(egitimX, egitimY)
print(ormanModeli.feature_importances_.round(3))

# Değişken adı düzeltildi
dogruluk = ormanModeli.score(testX, testY)
print(f"Doğruluk: {dogruluk:.3f}")
print(f"OOB skoru: {ormanModeli.oob_score_:.3f}")

# Çıktı:
# [0.036 0.04  0.267 0.046 0.224 0.227 0.034 0.127]
# Doğruluk: 0.900
# OOB skoru: 0.920