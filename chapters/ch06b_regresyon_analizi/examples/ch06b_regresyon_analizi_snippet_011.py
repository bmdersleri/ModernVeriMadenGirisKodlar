# Yanlış: alpha, dış testin kendi RMSE'sine bakılarak seçiliyor (sızıntı)
best_alpha = min(alphas, key=lambda a: root_mean_squared_error(
    y_test,
    Pipeline([("pre", preprocessor()), ("ridge", Ridge(alpha=a))])
    .fit(X_dev, y_dev).predict(X_test)))