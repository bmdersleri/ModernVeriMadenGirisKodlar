import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# k-NN kodundaki veri ve ayrım (aynı tohumlar)
np.random.seed(11)
ornek_sayisi = 250
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
churn_etiketi = (
    (sozlesme_suresi < 15).astype(int) + (aylik_fatura > 100).astype(int) >= 1
).astype(int)
oznitelik_matrisi = np.column_stack([sozlesme_suresi, aylik_fatura])
X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.3, random_state=11
)

# Ölçekleme ve SVM tek Pipeline'da; iki çekirdeği aynı C ile karşılaştırıyoruz
for cekirdek in ["linear", "rbf"]:
    svm_model = Pipeline([
        ("olcekleme", StandardScaler()),
        ("svm", SVC(kernel=cekirdek, C=1.0, random_state=42)),
    ])
    svm_model.fit(X_egitim, y_egitim)
    dogruluk = accuracy_score(y_test, svm_model.predict(X_test))
    svm = svm_model.named_steps["svm"]
    print(
        f"{cekirdek:6s} | test doğruluk: {dogruluk:.3f} | "
        f"destek vektörü: {svm.n_support_.sum()} / {len(X_egitim)} "
        f"(sınıf başına {svm.n_support_.tolist()})"
    )

# Ölçek farkı büyükse: toplam fatura (ay x TL) binlerce birimlik bir sütundur
toplam_fatura = sozlesme_suresi * aylik_fatura
genis_matris = np.column_stack([sozlesme_suresi, aylik_fatura, toplam_fatura])
G_egitim, G_test, gy_egitim, gy_test = train_test_split(
    genis_matris, churn_etiketi, test_size=0.3, random_state=11
)
ham_model = SVC(kernel="rbf", random_state=42).fit(G_egitim, gy_egitim)
olcekli_model = Pipeline([
    ("olcekleme", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=42)),
]).fit(G_egitim, gy_egitim)
print(f"3 öznitelik, ölçeklemesiz : {accuracy_score(gy_test, ham_model.predict(G_test)):.3f}")
print(f"3 öznitelik, ölçekli      : {accuracy_score(gy_test, olcekli_model.predict(G_test)):.3f}")

# SVM'in ham çıktısı: işaretli skor (döngüdeki son model, yani RBF, ile)
yeni_musteriler = np.array([[6, 90.0], [40, 90.0]])
skorlar = svm_model.decision_function(yeni_musteriler)
tahminler = svm_model.predict(yeni_musteriler)
for musteri, skor, tahmin in zip(yeni_musteriler, skorlar, tahminler):
    print(
        f"sözleşme={musteri[0]:.0f} ay, fatura={musteri[1]:.0f} TL -> "
        f"skor = {skor:+.3f}, tahmin = {tahmin}"
    )
# Çıktı: linear | test doğruluk: 0.867 | destek vektörü: 82 / 175 (sınıf başına [41, 41])
# Çıktı: rbf    | test doğruluk: 0.947 | destek vektörü: 52 / 175 (sınıf başına [26, 26])
# Çıktı: 3 öznitelik, ölçeklemesiz : 0.747
# Çıktı: 3 öznitelik, ölçekli      : 0.947
# Çıktı: sözleşme=6 ay, fatura=90 TL -> skor = +1.481, tahmin = 1
# Çıktı: sözleşme=40 ay, fatura=90 TL -> skor = -1.468, tahmin = 0