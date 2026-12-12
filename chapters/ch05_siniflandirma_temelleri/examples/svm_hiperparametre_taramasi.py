import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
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

# Ölçekleyici Pipeline'ın içinde: her katta yalnızca o katın eğitim kısmında öğrenilir
svm_boru_hatti = Pipeline([
    ("olcekleme", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=42)),
])
parametre_izgarasi = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": [0.01, 0.1, 1, 10],
}
katlar = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
arama = GridSearchCV(svm_boru_hatti, parametre_izgarasi, cv=katlar, scoring="accuracy")
arama.fit(X_egitim, y_egitim)  # test kümesi bu aşamada kullanılmaz

# Eğitim kümesindeki CV doğruluğu: satırlar C, sütunlar gamma
sonuclar = arama.cv_results_["mean_test_score"].reshape(4, 4)
print("CV doğruluğu   gamma=0.01  gamma=0.1  gamma=1  gamma=10")
for c, satir in zip(parametre_izgarasi["svm__C"], sonuclar):
    print(f"C={c:<6}       " + "  ".join(f"{d:8.3f}" for d in satir))
print(f"En iyi: {arama.best_params_}  CV doğruluğu: {arama.best_score_:.3f}")

# Test kümesine yalnızca bir kez, seçilen model için bakılır
test_dogrulugu = accuracy_score(y_test, arama.predict(X_test))
print(f"Test doğruluğu: {test_dogrulugu:.3f}")
# Çıktı: CV doğruluğu   gamma=0.01  gamma=0.1  gamma=1  gamma=10
# Çıktı: C=0.1             0.543     0.817     0.943     0.543
# Çıktı: C=1               0.789     0.954     0.960     0.954
# Çıktı: C=10              0.817     0.954     0.937     0.966
# Çıktı: C=100             0.937     0.960     0.966     0.966
# Çıktı: En iyi: {'svm__C': 100, 'svm__gamma': 1}  CV doğruluğu: 0.966
# Çıktı: Test doğruluğu: 1.000