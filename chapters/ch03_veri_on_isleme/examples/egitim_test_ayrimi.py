import pandas as pd
from sklearn.model_selection import train_test_split

# Ornek churn verisi: hedef degisken dengesiz dagilima sahip (azinlik sinifi churn=1)
churnVerisi = pd.DataFrame({
    "aylikFatura": [
        29.85, 56.95, 42.30, 38.50, 45.00, 60.20, 51.10, 80.00, 33.00, 90.00
    ],
    "churn": [0, 0, 0, 0, 1, 0, 0, 1, 0, 1],
})

ozellikler = churnVerisi.drop(columns=["churn"])
hedefDegisken = churnVerisi["churn"]

# stratify=hedefDegisken: churn orani egitim ve test kumesinde korunur
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, hedefDegisken, test_size=0.3, random_state=42, stratify=hedefDegisken
)

print("Egitim kumesi boyutu:", len(egitimX))
print("Test kumesi boyutu:", len(testX))
print("Egitimde churn orani:", egitimY.mean().round(2))
print("Testte churn orani:", testY.mean().round(2))

# Cikti:
# Egitim kumesi boyutu: 7
# Test kumesi boyutu: 3
# Egitimde churn orani: 0.29
# Testte churn orani: 0.33