import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Eğitim-test ayrımı örneğindeki fatura verisi ve aynı bölünme
faturalar = pd.DataFrame({"aylikFatura": [
    29.85, 56.95, 42.30, 38.50, 45.00, 60.20, 51.10, 80.00, 33.00, 90.00
]})
churn = [0, 0, 0, 0, 1, 0, 0, 1, 0, 1]
egitimX, testX = train_test_split(
    faturalar, test_size=0.3, random_state=42, stratify=churn
)

dogruScaler = StandardScaler().fit(egitimX)      # yalnızca eğitim
sizintiliScaler = StandardScaler().fit(faturalar)  # tüm veri: sızıntı

print("Test faturaları:", testX["aylikFatura"].tolist())
print("Ortalama  doğru:", dogruScaler.mean_.round(2),
      " sızıntılı:", sizintiliScaler.mean_.round(2))
print("Test z    doğru:", dogruScaler.transform(testX).ravel().round(2))
print("Test z sızıntılı:", sizintiliScaler.transform(testX).ravel().round(2))

# Çıktı:
# Test faturaları: [45.0, 33.0, 38.5]
# Ortalama  doğru: [58.63]  sızıntılı: [52.69]
# Test z    doğru: [-0.71 -1.33 -1.04]
# Test z sızıntılı: [-0.41 -1.05 -0.76]