# Yanlış: her düzey için sütun (kesimle birlikte eksik ranklı tasarım matrisi)
bad_pre = ColumnTransformer([("cat", OneHotEncoder(sparse_output=False), categorical_cols)])
bad = Pipeline([("pre", bad_pre), ("ols", LinearRegression())]).fit(X_dev, y_dev)