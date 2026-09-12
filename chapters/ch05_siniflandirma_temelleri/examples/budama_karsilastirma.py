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

# Farkli max_depth degerleriyle egitim/test dogrulugunu karsilastiriyoruz
derinlik_araligi = range(1, 15)
egitim_dogruluklari = []
test_dogruluklari = []

for derinlik in derinlik_araligi:
    model = DecisionTreeClassifier(max_depth=derinlik, random_state=7)
    model.fit(X_egitim, y_egitim)
    egitim_dogruluklari.append(accuracy_score(y_egitim, model.predict(X_egitim)))
    test_dogruluklari.append(accuracy_score(y_test, model.predict(X_test)))

# Budanmamis (asiri buyumus) agac ile min_samples_leaf ile sinirlanmis agaci karsilastir
agac_budanmamis = DecisionTreeClassifier(random_state=7)
agac_budanmamis.fit(X_egitim, y_egitim)
agac_budanmis = DecisionTreeClassifier(min_samples_leaf=10, random_state=7)
agac_budanmis.fit(X_egitim, y_egitim)

print(
    f"Budanmamis agac derinligi: {agac_budanmamis.get_depth()}, "
    f"test dogrulugu: {accuracy_score(y_test, agac_budanmamis.predict(X_test)):.3f}"
)
print(
    f"Budanmis agac derinligi: {agac_budanmis.get_depth()}, "
    f"test dogrulugu: {accuracy_score(y_test, agac_budanmis.predict(X_test)):.3f}"
)
# Çıktı: Budanmamis agac derinligi: 18, test dogrulugu: 0.733
# Çıktı: Budanmis agac derinligi: 6, test dogrulugu: 0.733

# max_depth arttikca egitim dogrulugu surekli yukselirken test dogrulugu bir
# noktada dususe geciyor
plt.figure(figsize=(7, 4.5))
plt.plot(
    list(derinlik_araligi), egitim_dogruluklari, marker="o", label="Egitim dogrulugu"
)
plt.plot(list(derinlik_araligi), test_dogruluklari, marker="s", label="Test dogrulugu")
plt.xlabel("max_depth (agac derinligi)")
plt.ylabel("Dogruluk orani")
plt.title("Asiri Ogrenme: Derinlik Arttikca Egitim/Test Ayrisiyor")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("budama_grafik.png", dpi=110)
# Çıktı: budama_grafik.png dosyasina kaydedildi; egitim egrisi 1.0'a
# yaklasirken test egrisi bir tepe sonrasi duzlesip hafif duser.