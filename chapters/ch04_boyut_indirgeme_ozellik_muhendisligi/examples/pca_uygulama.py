import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Sentetik müşteri verisi: 500 müşteri, 12 sayısal öznitelik
rastgeleUretici = np.random.default_rng(7)
temelSinyal = rastgeleUretici.normal(size=(500, 3))
# Korelasyonlu öznitelikler üretmek için temel sinyali karıştırıyoruz
karisimMatrisi = rastgeleUretici.normal(size=(3, 12))
ozniteliklerHam = temelSinyal @ karisimMatrisi + rastgeleUretici.normal(
    scale=0.5, size=(500, 12)
)

# 1) Ölçekleme: PCA ölçek farklarına duyarlıdır; birimler farklıysa standardize et
olcekleyici = StandardScaler()
ozniteliklerOlcekli = olcekleyici.fit_transform(ozniteliklerHam)

# 2) PCA uygulanıyor: tüm bileşenler tutuluyor ki varyans dağılımı görülsün
pcaModeli = PCA(random_state=42)
bilesenler = pcaModeli.fit_transform(ozniteliklerOlcekli)

# Özdeğerlere karşılık gelen açıklanan varyans oranı
aciklananVaryansOrani = pcaModeli.explained_variance_ratio_
kumulatifVaryans = np.cumsum(aciklananVaryansOrani)

print("İlk 5 bileşenin açıkladığı varyans oranı:")
print(np.round(aciklananVaryansOrani[:5], 3))
# Çıktı: [0.441 0.31  0.188 0.02  0.012]

print(
    "Özvektörlerin şekli (bileşen sayısı x öznitelik sayısı):",
    pcaModeli.components_.shape,
)
# Çıktı: Özvektörlerin şekli (bileşen sayısı x öznitelik sayısı): (12, 12)

# 3) Görselleştirme: açıklanan varyansın kümülatif eğrisi
plt.figure(figsize=(7, 4))
plt.plot(range(1, 13), kumulatifVaryans, marker="o")
plt.axhline(y=0.90, color="red", linestyle="--", label="%90 eşik")
plt.xlabel("Bileşen sayısı")
plt.ylabel("Kümülatif açıklanan varyans")
plt.title("PCA - Kümülatif Açıklanan Varyans Oranı")
plt.legend()
plt.tight_layout()
plt.savefig("pca_aciklanan_varyans.png")