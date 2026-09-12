# kfold_capraz_dogrulama.py
# 5-Fold çapraz doğrulama ile tek bölünmeye göre daha kararlı skor elde etme

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_val_score, train_test_split
)
from sklearn.metrics import f1_score

churnOzellikler, churnEtiketler = make_classification(
    n_samples=2000, n_features=10, weights=[0.85, 0.15], random_state=50
)

model = RandomForestClassifier(
    n_estimators=150, class_weight="balanced", random_state=50
)

# Tek seferlik bölünme: skor, bölünme şansına bağlıdır
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
    random_state=50
)
model.fit(xEgitim, yEgitim)
tekBolunmeSkoru = f1_score(yTest, model.predict(xTest))

# Sınıf oranını her katta koruyan 5-Fold çapraz doğrulama
katlayiciStratified = StratifiedKFold(n_splits=5, shuffle=True, random_state=50)
katSkorlariStratified = cross_val_score(
    model, churnOzellikler, churnEtiketler, cv=katlayiciStratified, scoring="f1"
)

# Karşılaştırma için sınıf oranını korumayan basit K-Fold
katlayiciBasit = KFold(n_splits=5, shuffle=True, random_state=50)
katSkorlariBasit = cross_val_score(
    model, churnOzellikler, churnEtiketler, cv=katlayiciBasit, scoring="f1"
)

print(f"Tek bölünme F1: {tekBolunmeSkoru:.3f}")
print(
    f"StratifiedKFold F1 ortalaması: {katSkorlariStratified.mean():.3f} "
    f"(std={katSkorlariStratified.std():.3f})"
)
print(
    f"Basit KFold F1 ortalaması: {katSkorlariBasit.mean():.3f} "
    f"(std={katSkorlariBasit.std():.3f})"
)
# Çıktı:
# Tek bölünme F1: 0.870
# StratifiedKFold F1 ortalaması: 0.890 (std=0.013)
# Basit KFold F1 ortalaması: 0.890 (std=0.030)