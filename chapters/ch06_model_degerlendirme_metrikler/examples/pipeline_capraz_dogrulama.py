# pipeline_capraz_dogrulama.py
# Dış test baştan ayrılır; model seçimi yalnız geliştirme verisinde,
# ölçekleyici her katın içinde fit edilerek yapılır

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

churnOzellikler, churnEtiketler = make_classification(
    n_samples=2000, n_features=10, weights=[0.85, 0.15], random_state=42
)

# 1) Dış test: seçim bitene kadar hiçbir hesaba girmez
xGelistirme, xTest, yGelistirme, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.2, stratify=churnEtiketler,
    random_state=42
)
katlayici = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 2) Doğru akış: Pipeline her katta ölçekleyiciyi yalnız eğitim katında fit eder
ortalamaF1 = {}
for cDegeri in (0.1, 1.0):
    hat = make_pipeline(StandardScaler(), LogisticRegression(C=cDegeri, max_iter=500))
    katSkorlari = cross_val_score(
        hat, xGelistirme, yGelistirme, cv=katlayici, scoring="f1"
    )
    ortalamaF1[cDegeri] = katSkorlari.mean()
    print(f"C={cDegeri}: CV F1 ortalaması={katSkorlari.mean():.3f} "
          f"(std={katSkorlari.std():.3f})")

# 3) Sızıntılı akış (karşılaştırma): ölçekleyici tüm geliştirme verisinde fit
xSizintili = StandardScaler().fit_transform(xGelistirme)
sizintiliSkorlar = cross_val_score(
    LogisticRegression(C=1.0, max_iter=500), xSizintili, yGelistirme,
    cv=katlayici, scoring="f1"
)
print(
    f"Sızıntılı akış, C=1.0: CV F1 ortalaması={sizintiliSkorlar.mean():.3f}"
)

# 4) Seçim: en yüksek ortalama F1; eşitlikte küçük C
enIyiC = max(sorted(ortalamaF1), key=lambda c: round(ortalamaF1[c], 3))
nihaiHat = make_pipeline(StandardScaler(), LogisticRegression(C=enIyiC, max_iter=500))
nihaiHat.fit(xGelistirme, yGelistirme)  # tüm geliştirme verisiyle yeniden fit

# 5) Dış test yalnız bir kez açılır
testF1 = f1_score(yTest, nihaiHat.predict(xTest))
print(f"Seçilen C={enIyiC}; dış test F1={testF1:.3f}")
# Çıktı:
# C=0.1: CV F1 ortalaması=0.761 (std=0.033)
# C=1.0: CV F1 ortalaması=0.767 (std=0.030)
# Sızıntılı akış, C=1.0: CV F1 ortalaması=0.767
# Seçilen C=1.0; dış test F1=0.770