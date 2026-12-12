# ols_normal_denklem.py
# Beş gözlemlik küçük örnekte normal denklemleri elle ve scikit-learn ile çözme

import numpy as np
from sklearn.linear_model import LinearRegression

# Beş müşteri: aylık veri kullanımı (GB) ve aylık fatura (TL)
usage_gb = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
charges = np.array([150.0, 170.0, 175.0, 200.0, 215.0])

# Tasarım matrisi: ilk sütun kesim (intercept) için 1'lerden oluşur
X = np.column_stack([np.ones_like(usage_gb), usage_gb])
xtx = X.T @ X
xty = X.T @ charges
print("X'X =", xtx.tolist())
print("X'y =", xty.tolist())

# Normal denklemler: (X'X) beta = X'y
beta = np.linalg.solve(xtx, xty)
print(f"Kesim = {beta[0]:.1f}, eğim = {beta[1]:.1f}")

# Uydurulan değerler, artıklar ve kareler toplamları
fitted = X @ beta
residuals = charges - fitted
rss = float((residuals**2).sum())
tss = float(((charges - charges.mean())**2).sum())
r2 = 1 - rss / tss
n, p = len(charges), 1
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print("Artıklar:", (residuals.round(1) + 0.0).tolist())
print(f"RSS = {rss:.1f}, TSS = {tss:.1f}")
print(f"R² = {r2:.4f}, düzeltilmiş R² = {adj_r2:.4f}")

# Aynı sonucu scikit-learn verir
model = LinearRegression().fit(usage_gb.reshape(-1, 1), charges)
print(f"sklearn: kesim = {model.intercept_:.1f}, eğim = {model.coef_[0]:.1f}")

# Şekil 7.1'deki 40 müşterilik sentetik veri: RSS, RMSE ve R²
rng = np.random.default_rng(42)
usage_40 = rng.uniform(2, 48, size=40)
charges_40 = 120 + 3.0 * usage_40 + rng.normal(0, 22, size=40)
fit_40 = LinearRegression().fit(usage_40.reshape(-1, 1), charges_40)
resid_40 = charges_40 - fit_40.predict(usage_40.reshape(-1, 1))
print(f"Şekil 7.1: fatura = {fit_40.intercept_:.1f} + {fit_40.coef_[0]:.2f} x GB")
print(f"RSS = {(resid_40**2).sum():.0f}, RMSE = {np.sqrt((resid_40**2).mean()):.1f} TL, "
      f"R² = {fit_40.score(usage_40.reshape(-1, 1), charges_40):.2f}")
# Çıktı:
# X'X = [[5.0, 30.0], [30.0, 220.0]]
# X'y = [910.0, 5780.0]
# Kesim = 134.0, eğim = 8.0
# Artıklar: [0.0, 4.0, -7.0, 2.0, 1.0]
# RSS = 70.0, TSS = 2630.0
# R² = 0.9734, düzeltilmiş R² = 0.9645
# sklearn: kesim = 134.0, eğim = 8.0
# Şekil 7.1: fatura = 127.7 + 2.72 x GB
# RSS = 9504, RMSE = 15.4 TL, R² = 0.84