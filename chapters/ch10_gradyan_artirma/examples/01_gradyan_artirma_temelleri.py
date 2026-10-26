import numpy as np
from sklearn.tree import DecisionTreeRegressor

# Basit doğrusal olmayan bir regresyon verisi üretiyoruz
rastgeleUretici = np.random.RandomState(42)
girisDegerleri = np.sort(rastgeleUretici.rand(80, 1) * 10, axis=0)
hedefDegerler = np.sin(girisDegerleri).ravel() + rastgeleUretici.normal(0, 0.1, 80)

# Başlangıç tahmini: hedefin ortalaması (sabit model)
toplamTahmin = np.full(hedefDegerler.shape, hedefDegerler.mean())
ogrenmeOrani = 0.3
agacSayisi = 5
agacListesi = []

for adim in range(agacSayisi):
    # Mevcut toplam tahminin artığını (residual) hesapla
    artikHata = hedefDegerler - toplamTahmin

    # Sığ bir ağaç (derinlik=2) artığa fit edilir
    sigAgac = DecisionTreeRegressor(max_depth=2, random_state=42)
    sigAgac.fit(girisDegerleri, artikHata)
    agacListesi.append(sigAgac)

    # Ağacın tahmini öğrenme oranı ile ölçeklenip toplam modele eklenir
    toplamTahmin = toplamTahmin + ogrenmeOrani * sigAgac.predict(girisDegerleri)

    kalanHataKaresi = np.mean((hedefDegerler - toplamTahmin) ** 2)
    print(f"Adım {adim + 1}: ortalama kare hata = {kalanHataKaresi:.4f}")