# Doğru: ilk düzey referans olarak atılır; katsayılar referansa göre fark olarak okunur
good_pre = ColumnTransformer([("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols)])
good = Pipeline([("pre", good_pre), ("ols", LinearRegression())]).fit(X_dev, y_dev)