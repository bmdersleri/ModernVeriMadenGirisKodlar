# artik_analizi.py
# OLS artıklarını sayılarla incele: eş varyans, eğrisellik, normallik, VIF ve etkili gözlem

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


df = pd.read_csv(veri_yolunu_bul("telco_fatura_regresyon.csv"))
numeric_cols = ["DataUsageGB", "CallMinutes", "NumServices", "tenure"]
categorical_cols = ["Contract", "InternetService"]
X = df[numeric_cols + categorical_cols]
y = df["MonthlyCharges"].to_numpy()

pre = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
])
model = Pipeline([("pre", pre), ("ols", LinearRegression())]).fit(X, y)
fitted = model.predict(X)
residuals = y - fitted
names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]

# 1) Eş varyans: artıkların yayılımı uydurulan değerle büyüyor mu?
quartile = pd.qcut(fitted, 4, labels=False)
sd_by_q = [residuals[quartile == q].std() for q in range(4)]
print("Artık std (uydurulan değer çeyrekleri):", ", ".join(f"{s:.1f}" for s in sd_by_q))
print(f"En üst / en alt çeyrek oranı: {sd_by_q[3] / sd_by_q[0]:.2f}")

# 2) Doğrusallık: veri kullanımı kutularında ortalama artık
bins = pd.cut(df["DataUsageGB"], [-0.1, 10, 20, 30, 40, 70])
print("Kutu başına ortalama artık (TL):")
print(pd.Series(residuals).groupby(bins, observed=True).mean().round(1).to_string())

# 3) Normallik: çarpıklık, fazla basıklık ve Q–Q doğrusuyla korelasyon
(_, _), (_, _, qq_r) = stats.probplot(residuals, dist="norm")
print(f"Çarpıklık = {stats.skew(residuals):.3f}, fazla basıklık = {stats.kurtosis(residuals):.3f}, Q–Q r = {qq_r:.4f}")

# 4) Çoklu doğrusal bağlantı: her öznitelik diğerlerinden regresyonla tahmin edilir
Z = pre.transform(X)
for j, name in enumerate(names):
    others = np.delete(Z, j, axis=1)
    r2_j = LinearRegression().fit(others, Z[:, j]).score(others, Z[:, j])
    if 1 / (1 - r2_j) > 2:
        print(f"VIF {name}: {1 / (1 - r2_j):.2f}")
print(f"tenure ile NumServices korelasyonu: {df['tenure'].corr(df['NumServices']):.3f}")

# Çiftten biri çıkarılınca öbürünün ham katsayısı ve standart hatası nasıl değişiyor?
dummies = pd.get_dummies(df[categorical_cols], drop_first=True, dtype=float)
raw = pd.concat([df[numeric_cols], dummies], axis=1)


def coef_and_se(columns, target):
    A = np.column_stack([np.ones(len(raw)), raw[columns].to_numpy()])
    beta = np.linalg.solve(A.T @ A, A.T @ y)
    res = y - A @ beta
    se = np.sqrt(res @ res / (len(y) - A.shape[1]) * np.diag(np.linalg.inv(A.T @ A)))
    pos = columns.index(target) + 1
    return beta[pos], se[pos]


all_cols = list(raw.columns)
for target, other in [("NumServices", "tenure"), ("tenure", "NumServices")]:
    full = coef_and_se(all_cols, target)
    reduced = coef_and_se([c for c in all_cols if c != other], target)
    print(f"{target}: tüm sütunlarla {full[0]:.2f} (SE {full[1]:.2f}); "
          f"{other} çıkarılınca {reduced[0]:.2f} (SE {reduced[1]:.2f})")

# 5) Uç gözlem: en pahalı fatura artığı, kaldıraç ve Cook mesafesiyle birlikte
design = np.column_stack([np.ones(len(Z)), Z])
leverage = np.diag(design @ np.linalg.inv(design.T @ design) @ design.T)
n, p = design.shape
s2 = (residuals**2).sum() / (n - p)
student = residuals / np.sqrt(s2 * (1 - leverage))
cook = student**2 / p * leverage / (1 - leverage)
i = int(np.argmax(y))
print(f"En pahalı fatura: {y[i]:.2f} TL, uydurulan {fitted[i]:.2f} TL, artık {residuals[i]:.1f} TL")
print(f"Standartlaştırılmış artık = {student[i]:.2f}, kaldıraç = {leverage[i]:.4f} (ortalama {p / n:.4f}), Cook = {cook[i]:.3f}")
print(f"|standartlaştırılmış artık| > 3 olan gözlem sayısı: {(np.abs(student) > 3).sum()}")
# Çıktı:
# Artık std (uydurulan değer çeyrekleri): 25.7, 33.2, 38.0, 60.2
# En üst / en alt çeyrek oranı: 2.34
# Kutu başına ortalama artık (TL):
# DataUsageGB
# (-0.1, 10.0]     8.5
# (10.0, 20.0]     4.3
# (20.0, 30.0]   -10.9
# (30.0, 40.0]   -15.6
# (40.0, 70.0]    11.9
# Çarpıklık = 0.525, fazla basıklık = 2.985, Q–Q r = 0.9837
# VIF NumServices: 10.56
# VIF tenure: 10.55
# tenure ile NumServices korelasyonu: 0.951
# NumServices: tüm sütunlarla 7.76 (SE 1.93); tenure çıkarılınca -0.60 (SE 0.60)
# tenure: tüm sütunlarla -0.77 (SE 0.17); NumServices çıkarılınca -0.12 (SE 0.05)
# En pahalı fatura: 838.16 TL, uydurulan 578.61 TL, artık 259.5 TL
# Standartlaştırılmış artık = 6.23, kaldıraç = 0.0126 (ortalama 0.0060), Cook = 0.055
# |standartlaştırılmış artık| > 3 olan gözlem sayısı: 20