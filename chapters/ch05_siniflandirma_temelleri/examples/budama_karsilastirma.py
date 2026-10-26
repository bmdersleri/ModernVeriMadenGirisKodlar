import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

np.random.seed(7)
ornek_sayisi = 300
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)
churn_etiketi = (
    (sozlesme_suresi < 12).astype(int) * 0.5
    + (sikayet_sayisi >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.2, ornek_sayisi)
) > 0.5
churn_etiketi = churn_etiketi.astype(int)
oznitelik_matrisi = np.column_stack([sozlesme_suresi, sikayet_sayisi])

X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.3, random_state=7
)

# Farklı max_depth değerleriyle eğitim/test doğruluğunu karşılaştırıyoruz
derinlik_araligi = range(1, 15)
egitim_dogruluklari = []
test_dogruluklari = []

for derinlik in derinlik_araligi:
    model = DecisionTreeClassifier(max_depth=derinlik, random_state=7)
    model.fit(X_egitim, y_egitim)
    egitim_dogruluklari.append(accuracy_score(y_egitim, model.predict(X_egitim)))
    test_dogruluklari.append(accuracy_score(y_test, model.predict(X_test)))

# Budanmamış (aşırı büyümüş) ağaç ile min_samples_leaf ile sınırlanmış ağacı
# karşılaştırıyoruz
agac_budanmamis = DecisionTreeClassifier(random_state=7)
agac_budanmamis.fit(X_egitim, y_egitim)
agac_budanmis = DecisionTreeClassifier(min_samples_leaf=10, random_state=7)
agac_budanmis.fit(X_egitim, y_egitim)

print(
    f"Budanmamış ağaç derinliği: {agac_budanmamis.get_depth()}, "
    f"test doğruluğu: {accuracy_score(y_test, agac_budanmamis.predict(X_test)):.3f}"
)
print(
    f"Budanmış ağaç derinliği: {agac_budanmis.get_depth()}, "
    f"test doğruluğu: {accuracy_score(y_test, agac_budanmis.predict(X_test)):.3f}"
)
# Çıktı: Budanmamış ağaç derinliği: 18, test doğruluğu: 0.733
# Çıktı: Budanmış ağaç derinliği: 6, test doğruluğu: 0.733

# max_depth arttıkça eğitim doğruluğu sürekli yükselir, test doğruluğu yükselmez
plt.figure(figsize=(7, 4.5))
plt.plot(
    list(derinlik_araligi), egitim_dogruluklari, marker="o", label="Eğitim doğruluğu"
)
plt.plot(list(derinlik_araligi), test_dogruluklari, marker="s", label="Test doğruluğu")
plt.xlabel("max_depth (ağaç derinliği)")
plt.ylabel("Doğruluk oranı")
plt.title("Aşırı öğrenme: derinlik arttıkça eğitim ve test ayrışıyor")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("budama_grafik.png", dpi=110)
# Sonuç: grafik budama_grafik.png dosyasına kaydedilir (Şekil 5.1).