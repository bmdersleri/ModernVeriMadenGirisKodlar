import pandas as pd
from sklearn.model_selection import train_test_split

# Örnek churn verisi: hedef değişken dengesiz dağılıma sahip (azınlık sınıfı churn=1)
churnVerisi = pd.DataFrame({
    "aylikFatura": [
        29.85, 56.95, 42.30, 38.50, 45.00, 60.20, 51.10, 80.00, 33.00, 90.00
    ],
    "churn": [0, 0, 0, 0, 1, 0, 0, 1, 0, 1],
})

ozellikler = churnVerisi.drop(columns=["churn"])
hedefDegisken = churnVerisi["churn"]

# stratify=hedefDegisken: churn oranı eğitim ve test kümesinde korunur
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, hedefDegisken, test_size=0.3, random_state=42, stratify=hedefDegisken
)

print("Eğitim kümesi boyutu:", len(egitimX))
print("Test kümesi boyutu:", len(testX))
print("Eğitimde churn oranı:", egitimY.mean().round(2))
print("Testte churn oranı:", testY.mean().round(2))

# Çıktı:
# Eğitim kümesi boyutu: 7
# Test kümesi boyutu: 3
# Eğitimde churn oranı: 0.29
# Testte churn oranı: 0.33