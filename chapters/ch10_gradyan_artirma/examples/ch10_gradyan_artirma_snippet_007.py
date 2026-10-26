import numpy as np
from sklearn.tree import DecisionTreeRegressor


def veriUret(tohum):
    # bolum10_kod01 ile aynı süreç: x ∈ [0, 10], y = sin x + gürültü
    uretici = np.random.RandomState(tohum)
    x = np.sort(uretici.rand(80, 1) * 10, axis=0)
    y = np.sin(x).ravel() + uretici.normal(0, 0.1, 80)
    return x, y


egitimX, egitimY = veriUret(42)       # bolum10_kod01'in eğitim verisi
dogrulamaX, dogrulamaY = veriUret(7)  # aynı süreçten bağımsız doğrulama

ogrenmeOrani, agacSayisi = 0.3, 200
egitimF = np.full(80, egitimY.mean())
dogrulamaF = np.full(80, egitimY.mean())
egitimHata, dogrulamaHata = [], []
for adim in range(agacSayisi):
    agac = DecisionTreeRegressor(max_depth=2, random_state=42)
    agac.fit(egitimX, egitimY - egitimF)
    egitimF += ogrenmeOrani * agac.predict(egitimX)
    dogrulamaF += ogrenmeOrani * agac.predict(dogrulamaX)
    egitimHata.append(np.mean((egitimY - egitimF) ** 2))
    dogrulamaHata.append(np.mean((dogrulamaY - dogrulamaF) ** 2))

enIyi = int(np.argmin(dogrulamaHata))
enDusuk = dogrulamaHata[enIyi]
print(f"Doğrulama hatası en düşük: {enIyi + 1}. ağaç ({enDusuk:.4f})")
print(f"200 ağaçta: eğitim {egitimHata[-1]:.4f}, doğrulama {dogrulamaHata[-1]:.4f}")
# Çıktı:
# Doğrulama hatası en düşük: 34. ağaç (0.0139)
# 200 ağaçta: eğitim 0.0001, doğrulama 0.0194