# SMOTE bütün veri üzerinde uygulanmaktadır.
# Test kümesi hakkında sentetik bilgi oluşur.
# Ölçüm sonucu güvenilmez hâle gelir.
x_dengeli, y_dengeli = SMOTE().fit_resample(x_tum, y_tum)