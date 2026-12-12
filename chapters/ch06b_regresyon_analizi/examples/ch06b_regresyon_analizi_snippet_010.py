# Doğru: ölçekleme Pipeline içinde; her katta yalnızca eğitim katından öğrenilir
ridge = Pipeline([
    ("pre", preprocessor()),
    ("ridge", Ridge(alpha=1000)),
]).fit(X_dev, y_dev)