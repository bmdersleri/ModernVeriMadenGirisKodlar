import numpy as np
from sklearn.tree import DecisionTreeRegressor

# Basit dogrusal olmayan bir regresyon verisi uretiyoruz
rastgeleUretici = np.random.RandomState(42)
girisDegerleri = np.sort(rastgeleUretici.rand(80, 1) * 10, axis=0)
hedefDegerler = np.sin(girisDegerleri).ravel() + rastgeleUretici.normal(0, 0.1, 80)

# Baslangic tahmini: hedefin ortalamasi (sabit model)
toplamTahmin = np.full(hedefDegerler.shape, hedefDegerler.mean())
ogrenmeOrani = 0.3
agacSayisi = 5
agacListesi = []

for adim in range(agacSayisi):
    # Mevcut toplam tahminin artigini (residual) hesapla
    artikHata = hedefDegerler - toplamTahmin

    # Sig bir agac (derinlik=2) artiga fit edilir
    sigAgac = DecisionTreeRegressor(max_depth=2, random_state=42)
    sigAgac.fit(girisDegerleri, artikHata)
    agacListesi.append(sigAgac)

    # Agacin tahmini ogrenme orani ile olceklenip toplam modele eklenir
    toplamTahmin = toplamTahmin + ogrenmeOrani * sigAgac.predict(girisDegerleri)

    kalanHataKaresi = np.mean((hedefDegerler - toplamTahmin) ** 2)
    print(f"Adim {adim + 1}: ortalama kare hata = {kalanHataKaresi:.4f}")

# Cikti:
# Adim 1: ortalama kare hata = 0.2952
# Adim 2: ortalama kare hata = 0.2138
# Adim 3: ortalama kare hata = 0.1587
# Adim 4: ortalama kare hata = 0.1201
# Adim 5: ortalama kare hata = 0.0933