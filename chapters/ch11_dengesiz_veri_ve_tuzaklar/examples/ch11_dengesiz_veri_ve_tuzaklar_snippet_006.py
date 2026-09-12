# Hatalı: Sadece doğruluğu raporlamak azınlık sorununu gizler.
# Doğru: Azınlık sınıfı için precision, recall ve PR-AUC de hesaplanır.
# Çıktı: Değerlendirme iş gereksinimine göre genişler.

from sklearn.metrics import accuracy_score, recall_score

dogruluk = accuracy_score(test_hedefi, tahminler)
azınlik_recall = recall_score(test_hedefi, tahminler)
print(dogruluk, azınlik_recall)