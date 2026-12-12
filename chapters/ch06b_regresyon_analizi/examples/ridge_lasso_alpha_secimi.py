# ridge_lasso_alpha_secimi.py
# RidgeCV ve LassoCV ile ceza katsayısını (alpha) seçme; lasso ile öznitelik eleme

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import (ElasticNet, Lasso, LassoCV, LinearRegression,
                                  Ridge, RidgeCV)
from sklearn.model_selection import GridSearchCV, KFold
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
y = df["MonthlyCharges"]
kfold = KFold(n_splits=5, shuffle=True, random_state=42)


def preprocessor():
    # Ceza ölçeğe duyarlıdır: sayısal sütunlar standartlaştırılır
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
    ])


def one_se_alpha(alphas, mse_by_fold):
    """En küçük CV hatasının bir standart hatası içinde kalan EN BÜYÜK alpha."""
    mean = mse_by_fold.mean(axis=1)
    se = mse_by_fold.std(axis=1, ddof=1) / np.sqrt(mse_by_fold.shape[1])
    best = int(np.argmin(mean))
    return alphas[best], alphas[mean <= mean[best] + se[best]].max()


# Ridge: scoring verilmezse katlarda R² ölçülür; seçim ölçütünü (MSE) açıkça yazıyoruz
ridge_grid = np.logspace(-1, 4, 60)
ridge_cv = Pipeline([("pre", preprocessor()),
                     ("ridge", RidgeCV(alphas=ridge_grid, cv=kfold, scoring="neg_mean_squared_error"))]).fit(X, y)
ridge_default = Pipeline([("pre", preprocessor()), ("ridge", RidgeCV(alphas=ridge_grid, cv=kfold))]).fit(X, y)
print(f"RidgeCV (MSE ölçütü): alpha = {ridge_cv.named_steps['ridge'].alpha_:.2f}")
print(f"RidgeCV (varsayılan ölçüt): alpha = {ridge_default.named_steps['ridge'].alpha_:.2f}")

# 1-SE alpha için katlara göre MSE gerekir; GridSearchCV bunu ayrı ayrı verir
search = GridSearchCV(Pipeline([("pre", preprocessor()), ("ridge", Ridge())]),
                      {"ridge__alpha": ridge_grid}, cv=kfold,
                      scoring="neg_mean_squared_error").fit(X, y)
ridge_mse = -np.column_stack([search.cv_results_[f"split{k}_test_score"] for k in range(5)])
ridge_min, ridge_1se = one_se_alpha(ridge_grid, ridge_mse)
print(f"Ridge 1-SE alpha = {ridge_1se:.2f}")

# Lasso: LassoCV kendi alpha yolunu ve katlara göre MSE'yi saklar
lasso_cv = Pipeline([("pre", preprocessor()),
                     ("lasso", LassoCV(alphas=np.logspace(-2, 2.5, 60), cv=kfold,
                                       random_state=42, max_iter=50000))]).fit(X, y)
lasso_model = lasso_cv.named_steps["lasso"]
lasso_min, lasso_1se = one_se_alpha(np.asarray(lasso_model.alphas_), lasso_model.mse_path_)
print(f"LassoCV alpha = {lasso_min:.4f}; Lasso 1-SE alpha = {lasso_1se:.2f}")

# Aynı veride farklı cezaların katsayıları (TL / standart sapma; kukla sütunlar TL)
names = [n.split("__", 1)[1] for n in preprocessor().fit(X).get_feature_names_out()]
fits = {
    "OLS": LinearRegression(),
    "Ridge CV": Ridge(alpha=ridge_min),
    "Ridge 1-SE": Ridge(alpha=ridge_1se),
    "Lasso CV": Lasso(alpha=lasso_min, max_iter=50000),
    "Lasso 1-SE": Lasso(alpha=lasso_1se, max_iter=50000),
}
coefs = {}
for label, estimator in fits.items():
    fitted = Pipeline([("pre", preprocessor()), ("m", estimator)]).fit(X, y)
    coefs[label] = fitted.named_steps["m"].coef_
table = pd.DataFrame(coefs, index=names).round(2) + 0.0  # -0.00 yerine 0.00
print(table.to_string())
print("Sıfır katsayı sayısı:", {k: int((v == 0).sum()) for k, v in coefs.items()})

# Lasso yolu: her katsayının ilk kez sıfırlandığı alpha, eleme sırasını verir
Z = preprocessor().fit_transform(X)
first_zero = {}
for alpha in np.logspace(-2, 2.5, 200):
    coef = Lasso(alpha=alpha, max_iter=50000).fit(Z, y).coef_
    for name, value in zip(names, coef):
        if value == 0 and name not in first_zero:
            first_zero[name] = alpha
print("Lasso eleme sırası:", " > ".join(f"{n} ({a:.2f})" for n, a in first_zero.items()))

# Elastic net: ilişkili çift (tenure, NumServices) için lasso birini seçer, elastic net ikisini tutar
pair = {}
for label, estimator in {"Lasso": Lasso(alpha=1.0, max_iter=50000),
                         "ElasticNet (l1_ratio=0.5)": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=50000)}.items():
    fitted = Pipeline([("pre", preprocessor()), ("m", estimator)]).fit(X, y)
    pair[label] = fitted.named_steps["m"].coef_[[2, 3]]
print((pd.DataFrame(pair, index=["NumServices", "tenure"]).round(2) + 0.0).to_string())
# Çıktı:
# RidgeCV (MSE ölçütü): alpha = 1.54
# RidgeCV (varsayılan ölçüt): alpha = 2.76
# Ridge 1-SE alpha = 76.09
# LassoCV alpha = 0.0169; Lasso 1-SE alpha = 1.63
#                                 OLS  Ridge CV  Ridge 1-SE  Lasso CV  Lasso 1-SE
# DataUsageGB                  101.77    101.55       93.62    101.70       96.12
# CallMinutes                    5.67      5.65        5.08      5.65        3.46
# NumServices                   14.13     13.83        6.79     13.77        0.00
# tenure                       -16.00    -15.68       -8.25    -15.64       -0.63
# Contract_One year            -24.87    -24.62      -16.30    -24.73      -11.61
# Contract_Two year            -43.39    -43.06      -31.50    -43.25      -30.18
# InternetService_Fiber optic   53.24     52.92       42.58     53.11       42.28
# InternetService_No            21.84     21.18        2.70     21.54        0.00
# Sıfır katsayı sayısı: {'OLS': 0, 'Ridge CV': 0, 'Ridge 1-SE': 0, 'Lasso CV': 0, 'Lasso 1-SE': 2}
# Lasso eleme sırası: NumServices (0.71) > InternetService_No (1.34) > tenure (2.25) > Contract_One year (3.07) > CallMinutes (4.66) > Contract_Two year (6.37) > InternetService_Fiber optic (13.20) > DataUsageGB (105.96)
#              Lasso  ElasticNet (l1_ratio=0.5)
# NumServices   0.00                       0.69
# tenure       -1.35                      -0.80