# Doğru: alpha geliştirme verisinde çapraz doğrulamayla seçilir, test bir kez açılır
model = Pipeline([
    ("pre", preprocessor()),
    ("ridge", RidgeCV(alphas=alphas, scoring="neg_mean_squared_error")),
]).fit(X_dev, y_dev)
print(root_mean_squared_error(y_test, model.predict(X_test)))