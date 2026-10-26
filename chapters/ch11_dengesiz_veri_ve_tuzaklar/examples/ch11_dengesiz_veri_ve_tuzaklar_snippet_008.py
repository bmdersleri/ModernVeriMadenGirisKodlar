# bolum11_kod01'in devamı (parça).
# Hatalı: Sadece doğruluğu raporlamak azınlık sorununu gizler.
# Doğru: Azınlık sınıfı için duyarlılık (ve ileride PR-AUC) de hesaplanır.

from sklearn.metrics import accuracy_score, recall_score

dogruluk = accuracy_score(test_hedefi, tahminler)
azinlik_duyarlilik = recall_score(test_hedefi, tahminler)
print(f"Doğruluk: {dogruluk:.3f}, azınlık duyarlılığı: {azinlik_duyarlilik:.3f}")
# Çıktı: Doğruluk: 0.938, azınlık duyarlılığı: 0.000