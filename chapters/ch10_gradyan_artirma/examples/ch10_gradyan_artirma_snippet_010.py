# Dogru: num_leaves, 2^max_depth degerinin altinda tutulur (kural: < 2^max_depth)
model = LGBMClassifier(max_depth=5, num_leaves=24)  # 2^5=32 sinirinin altinda