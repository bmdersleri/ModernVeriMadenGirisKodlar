import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Budama Stratejileri Karşılaştırması kodundaki veri ve ayrım (aynı tohumlar)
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

# 1) Tam büyümüş ağacın en zayıf halka dizisi: her α bir alt ağaca karşılık gelir
budama_yolu = DecisionTreeClassifier(random_state=7).cost_complexity_pruning_path(
    X_egitim, y_egitim
)
aday_alfalar = budama_yolu.ccp_alphas[:-1]  # son α yalnızca kökü bırakır

# 2) Her α için 5 katlı çapraz doğrulama; yalnızca eğitim kümesi kullanılır
cv_ortalamalari = [
    cross_val_score(
        DecisionTreeClassifier(ccp_alpha=alfa, random_state=7),
        X_egitim, y_egitim, cv=5,
    ).mean()
    for alfa in aday_alfalar
]
en_iyi_sira = int(np.argmax(cv_ortalamalari))
en_iyi_alfa = aday_alfalar[en_iyi_sira]

# 3) Seçilen α ile tüm eğitim kümesinde yeniden eğit, test kümesine bir kez bak
tam_agac = DecisionTreeClassifier(random_state=7).fit(X_egitim, y_egitim)
budanmis_agac = DecisionTreeClassifier(ccp_alpha=en_iyi_alfa, random_state=7)
budanmis_agac.fit(X_egitim, y_egitim)

print(f"Aday α sayısı: {len(aday_alfalar)}")
print(
    f"Budanmamış ağaç: {tam_agac.get_n_leaves()} yaprak, "
    f"CV doğruluğu {cv_ortalamalari[0]:.3f}"
)
print(
    f"Seçilen α = {en_iyi_alfa:.4f}: {budanmis_agac.get_n_leaves()} yaprak, "
    f"CV doğruluğu {cv_ortalamalari[en_iyi_sira]:.3f}"
)
test_dogrulugu = accuracy_score(y_test, budanmis_agac.predict(X_test))
print(f"Budanmış ağacın test doğruluğu (tek kez): {test_dogrulugu:.3f}")