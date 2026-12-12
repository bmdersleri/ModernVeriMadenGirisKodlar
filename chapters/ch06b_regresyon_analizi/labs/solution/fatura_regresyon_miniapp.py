# fatura_regresyon_miniapp.py
# Telco aylık faturası için uçtan uca regresyon: modelleri CV ile karşılaştır, testi bir kez aç

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


SEED = 42
NUMERIC = ["DataUsageGB", "CallMinutes", "NumServices", "tenure"]
CATEGORICAL = ["Contract", "InternetService"]
ONE_HOT = ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL)


def linear_preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NUMERIC), ONE_HOT])


def poly_preprocessor():
    # Eğrisellik veri kullanımından geliyor: yalnız DataUsageGB için x ve x² üretilir
    usage_poly = Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                           ("scale", StandardScaler())])
    others = [c for c in NUMERIC if c != "DataUsageGB"]
    return ColumnTransformer([("usage", usage_poly, ["DataUsageGB"]),
                              ("num", StandardScaler(), others), ONE_HOT])


def build_models():
    alphas = np.logspace(-2, 4, 40)
    inner = KFold(n_splits=5, shuffle=True, random_state=SEED)
    tree_search = GridSearchCV(DecisionTreeRegressor(random_state=SEED),
                               {"max_depth": [3, 4, 5, 6]}, cv=inner,
                               scoring="neg_root_mean_squared_error")
    return {
        "OLS": Pipeline([("pre", linear_preprocessor()), ("m", LinearRegression())]),
        "Ridge (RidgeCV)": Pipeline([("pre", linear_preprocessor()),
                                     ("m", RidgeCV(alphas=alphas, scoring="neg_mean_squared_error"))]),
        "Lasso (LassoCV)": Pipeline([("pre", linear_preprocessor()),
                                     ("m", LassoCV(cv=inner, random_state=SEED, max_iter=50000))]),
        "Regresyon ağacı": Pipeline([("pre", linear_preprocessor()), ("m", tree_search)]),
        "OLS + GB²": Pipeline([("pre", poly_preprocessor()), ("m", LinearRegression())]),
    }


def main():
    df = pd.read_csv(veri_yolunu_bul("telco_fatura_regresyon.csv"))
    X, y = df[NUMERIC + CATEGORICAL], df["MonthlyCharges"]
    # 1) Dış test baştan ayrılır; seçim bitene kadar kullanılmaz
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"Geliştirme: {len(X_dev)} gözlem, dış test: {len(X_test)} gözlem")

    # 2) Aday modeller yalnız geliştirme verisinde 5 katlı CV ile karşılaştırılır
    kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()
    cv_rmse = {}
    for name, model in models.items():
        scores = -cross_val_score(model, X_dev, y_dev, cv=kfold,
                                  scoring="neg_root_mean_squared_error")
        cv_rmse[name] = scores.mean()
        print(f"{name:16s} CV RMSE = {scores.mean():6.2f} TL (std {scores.std(ddof=1):.2f})")

    # 3) En düşük CV RMSE'li model geliştirme verisinin tamamıyla yeniden eğitilir
    best_name = min(cv_rmse, key=cv_rmse.get)
    best = models[best_name].fit(X_dev, y_dev)
    print(f"Seçilen model: {best_name}")

    # 4) Dış test yalnız bir kez açılır
    pred = best.predict(X_test)
    print(f"Dış test: RMSE = {root_mean_squared_error(y_test, pred):.2f} TL, "
          f"MAE = {mean_absolute_error(y_test, pred):.2f} TL, R² = {r2_score(y_test, pred):.3f}")

    # 5) Artık analizi: seçilen modelde sorunlar bitti mi?
    fitted_dev = best.predict(X_dev)
    residuals = y_dev.to_numpy() - fitted_dev
    quartile = pd.qcut(fitted_dev, 4, labels=False)
    sd = [residuals[quartile == q].std() for q in range(4)]
    print("Artık std (uydurulan değer çeyrekleri):", ", ".join(f"{s:.1f}" for s in sd))
    usage_bins = pd.cut(X_dev["DataUsageGB"], [-0.1, 10, 20, 30, 40, 70])
    print("Kutu başına ortalama artık (TL):",
          ", ".join(f"{v:.1f}" for v in pd.Series(residuals).groupby(usage_bins.to_numpy(), observed=True).mean()))
    print(f"Çarpıklık = {stats.skew(residuals):.3f}, fazla basıklık = {stats.kurtosis(residuals):.3f}")

    # 6) Eğrisellik giderilince katsayı yorumu da değişir: internetsiz müşterinin katsayısı
    for name in ["OLS", "OLS + GB²"]:
        fitted_model = models[name].fit(X_dev, y_dev)
        feature_names = fitted_model.named_steps["pre"].get_feature_names_out()
        coef = fitted_model.named_steps["m"].coef_[list(feature_names).index("cat__InternetService_No")]
        print(f"{name:10s} InternetService_No katsayısı: {coef:+.2f} TL (DSL'e göre)")


if __name__ == "__main__":
    main()
# Çıktı:
# Geliştirme: 1200 gözlem, dış test: 300 gözlem
# OLS              CV RMSE =  42.16 TL (std 1.28)
# Ridge (RidgeCV)  CV RMSE =  42.16 TL (std 1.28)
# Lasso (LassoCV)  CV RMSE =  42.18 TL (std 1.25)
# Regresyon ağacı  CV RMSE =  45.55 TL (std 1.10)
# OLS + GB²        CV RMSE =  38.43 TL (std 1.31)
# Seçilen model: OLS + GB²
# Dış test: RMSE = 34.64 TL, MAE = 26.32 TL, R² = 0.915
# Artık std (uydurulan değer çeyrekleri): 20.3, 30.1, 39.0, 54.1
# Kutu başına ortalama artık (TL): -0.3, -1.0, 2.0, 2.8, -4.3
# Çarpıklık = -0.009, fazla basıklık = 2.135
# OLS        InternetService_No katsayısı: +19.26 TL (DSL'e göre)
# OLS + GB²  InternetService_No katsayısı: -32.87 TL (DSL'e göre)