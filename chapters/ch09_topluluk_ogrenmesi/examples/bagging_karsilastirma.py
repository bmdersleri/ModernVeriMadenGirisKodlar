import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

# Churn benzeri sentetik bir sınıflandırma veri seti üretiyoruz
ozellikler, etiketler = make_classification(
    n_samples=500, n_features=10, n_informative=6,
    n_redundant=2, random_state=7
)

# Farklı random_state değerleriyle tek ağaç ile bagging'in
# doğruluk varyansını karşılaştırıyoruz
tekAgacDogruluklari = []
baggingDogruluklari = []

for durumTohumu in range(10):
    egitimX, testX, egitimY, testY = train_test_split(
        ozellikler, etiketler, test_size=0.3, random_state=durumTohumu
    )

    # Tek karar ağacı: budanmamış, derin ve yüksek varyanslı
    tekAgac = DecisionTreeClassifier(random_state=durumTohumu)
    tekAgac.fit(egitimX, egitimY)
    tekAgacDogruluklari.append(accuracy_score(testY, tekAgac.predict(testX)))

    # Bagging: 50 ağacın bootstrap örnekleriyle eğitilip oylanması
    baggingModeli = BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=50, random_state=durumTohumu
    )
    baggingModeli.fit(egitimX, egitimY)
    baggingDogruluklari.append(accuracy_score(testY, baggingModeli.predict(testX)))

print(f"Tek ağaç   -> ortalama: {np.mean(tekAgacDogruluklari):.3f}, "
      f"std sapma: {np.std(tekAgacDogruluklari):.3f}")
print(f"Bagging(50)-> ortalama: {np.mean(baggingDogruluklari):.3f}, "
      f"std sapma: {np.std(baggingDogruluklari):.3f}")

# Çıktı:
# Tek ağaç   -> ortalama: 0.749, std sapma: 0.033
# Bagging(50)-> ortalama: 0.835, std sapma: 0.028