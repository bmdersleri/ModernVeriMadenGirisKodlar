# Veri önce ayrılır.
# SMOTE pipeline içinde yalnızca fit aşamasında çalışır.
# Test kümesi gerçek dağılımını korur.
x_egitim, x_test, y_egitim, y_test = train_test_split(
    x_tum, y_tum, stratify=y_tum, random_state=42
)