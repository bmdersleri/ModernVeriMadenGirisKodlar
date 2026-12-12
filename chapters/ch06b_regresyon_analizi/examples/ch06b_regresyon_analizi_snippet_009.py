# Yanlış: sayısal sütunlar ölçeklenmeden cezalandırılıyor
raw_pre = ColumnTransformer([
    ("num", "passthrough", numeric_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
])
ridge = Pipeline([("pre", raw_pre), ("ridge", Ridge(alpha=1000))]).fit(X_dev, y_dev)