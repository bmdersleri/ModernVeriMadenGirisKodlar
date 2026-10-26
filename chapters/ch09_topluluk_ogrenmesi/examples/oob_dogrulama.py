import time
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Orta büyüklükte sentetik veri seti
ozellikler, etiketler = make_classification(
    n_samples=1000, n_features=15, n_informative=10, random_state=3
)

# oob_score=True: bootstrap dışı gözlemler otomatik olarak doğrulama için kullanılır
baslangicZamani = time.time()
ormanModeli = RandomForestClassifier(
    n_estimators=300, oob_score=True, random_state=3, n_jobs=-1
)
ormanModeli.fit(ozellikler, etiketler)
oobSuresi = time.time() - baslangicZamani

print(f"OOB skoru          : {ormanModeli.oob_score_:.3f}")
print(f"OOB hesaplama süresi: {oobSuresi:.2f} saniye")

# Karşılaştırma için 5-katlamalı çapraz doğrulama
baslangicZamani = time.time()
cvSkorlari = cross_val_score(
    RandomForestClassifier(n_estimators=300, random_state=3, n_jobs=-1),
    ozellikler, etiketler, cv=5
)
cvSuresi = time.time() - baslangicZamani

print(f"5-katlamalı CV ort.: {cvSkorlari.mean():.3f}")
print(f"CV hesaplama süresi : {cvSuresi:.2f} saniye")

# Çıktı:
# OOB skoru          : 0.899
# OOB hesaplama süresi: 0.27 saniye
# 5-katlamalı CV ort.: 0.896
# CV hesaplama süresi : 1.33 saniye