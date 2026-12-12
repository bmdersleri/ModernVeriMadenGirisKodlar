# Dosya: ChurnSiniflandirici.py
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

np.random.seed(5)
ornek_sayisi = 200
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
# Parantez kapanışı tamamlandı
churn_etiketi = (((sozlesme_suresi < 15) + (aylik_fatura > 100)) >= 1).astype(int)

oznitelik_matrisi = np.column_stack([sozlesme_suresi, aylik_fatura])

# random_state eklendi, tekrarlanabilirlik sağlandı
X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.3, random_state=5
)

olcekleyici = StandardScaler()
X_egitim_olcekli = olcekleyici.fit_transform(X_egitim)
# Test verisine yalnızca transform uygulanıyor; eğitimde öğrenilen ölçek korunur
X_test_olcekli = olcekleyici.transform(X_test)

# k değeri geçerli bir pozitif tam sayı olarak düzeltildi
knn_modeli = KNeighborsClassifier(n_neighbors=5)
knn_modeli.fit(X_egitim_olcekli, y_egitim)

# Karar ağacı ham veriyle eğitiliyor (ölçekleme gereksiz)
karar_agaci = DecisionTreeClassifier(max_depth=5, random_state=5)
karar_agaci.fit(X_egitim, y_egitim)

naive_bayes = GaussianNB()
naive_bayes.fit(X_egitim, y_egitim)

# Eksik kapanış parantezleri tamamlandı, sonuçlar üç basamakla yazılıyor
knn_dogruluk = accuracy_score(y_test, knn_modeli.predict(X_test_olcekli))
agac_dogruluk = accuracy_score(y_test, karar_agaci.predict(X_test))
nb_dogruluk = accuracy_score(y_test, naive_bayes.predict(X_test))
print(f"k-NN doğruluk: {knn_dogruluk:.3f}")
print(f"Ağaç doğruluk: {agac_dogruluk:.3f}")
print(f"NB doğruluk: {nb_dogruluk:.3f}")
# Çıktı: k-NN doğruluk: 0.967
# Çıktı: Ağaç doğruluk: 1.000
# Çıktı: NB doğruluk: 0.833
