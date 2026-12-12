# Doğru: çapraz doğrulanmış RMSE ve artık yayılımı birlikte raporlanıyor
fitted = ols.predict(X_dev)
residuals = y_dev.to_numpy() - fitted
cv_rmse = -cross_val_score(ols, X_dev, y_dev, cv=KFold(5, shuffle=True, random_state=42),
                           scoring="neg_root_mean_squared_error").mean()
quartile = pd.qcut(fitted, 4, labels=False)
print(f"CV RMSE = {cv_rmse:.2f} TL")
print("Artık std (çeyrekler):", [round(float(residuals[quartile == q].std()), 1) for q in range(4)])