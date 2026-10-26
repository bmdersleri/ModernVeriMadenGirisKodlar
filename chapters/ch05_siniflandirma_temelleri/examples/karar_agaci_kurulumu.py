import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Basitleştirilmiş churn veri kümesi: sozlesme_suresi (ay), aylik_fatura (TL),
# sikayet_sayisi
np.random.seed(42)
ornek_sayisi = 200
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)

# Churn etiketini basit bir kurala göre simüle ediyoruz: kısa sözleşme ve
# yüksek şikâyet ayrılma puanını artırır, üzerine gürültü eklenir
churn_etiketi = (
    (sozlesme_suresi < 12).astype(int) * 0.5
    + (sikayet_sayisi >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.15, ornek_sayisi)
) > 0.5
churn_etiketi = churn_etiketi.astype(int)

oznitelik_matrisi = np.column_stack([sozlesme_suresi, aylik_fatura, sikayet_sayisi])

# Veriyi eğitim ve test olarak ayırıyoruz
X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.25, random_state=42
)

# Karar ağacını kuruyoruz; kriter olarak Gini indeksini kullanıyoruz (varsayılan)
karar_agaci = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
karar_agaci.fit(X_egitim, y_egitim)

tahmin_sonuclari = karar_agaci.predict(X_test)
dogruluk_orani = accuracy_score(y_test, tahmin_sonuclari)

print(f"Test doğruluk oranı: {dogruluk_orani:.3f}")
print(f"Kök düğümde seçilen öznitelik indeksi: {karar_agaci.tree_.feature[0]}")
# Çıktı: Test doğruluk oranı: 0.660
# Çıktı: Kök düğümde seçilen öznitelik indeksi: 2