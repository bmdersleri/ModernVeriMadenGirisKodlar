import numpy as np
from sklearn.decomposition import PCA

# 5000 müşteri, 60 öznitelik içeren sentetik yüksek boyutlu veri
rastgeleUretici = np.random.default_rng(42)
yuksekBoyutluVeri = rastgeleUretici.normal(size=(5000, 60))

print("İndirgeme öncesi şekil:", yuksekBoyutluVeri.shape)
# Çıktı: İndirgeme öncesi şekil: (5000, 60)

# %90 varyansı koruyacak şekilde bileşen sayısı otomatik seçiliyor
boyutIndirgeyici = PCA(n_components=0.90, random_state=42)
indirgenmisVeri = boyutIndirgeyici.fit_transform(yuksekBoyutluVeri)

print("İndirgeme sonrası şekil:", indirgenmisVeri.shape)
# Çıktı: İndirgeme sonrası şekil: (5000, 53)