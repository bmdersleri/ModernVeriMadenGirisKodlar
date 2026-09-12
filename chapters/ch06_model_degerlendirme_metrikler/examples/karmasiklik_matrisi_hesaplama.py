# karmasiklik_matrisi_hesaplama.py
# Telco Churn verisinde karmaşıklık matrisi hesaplama ve yorumlama

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Churn'e benzer dengesiz sentetik veri üretimi (%12 churn oranı)
churnOzellikler, churnEtiketler = make_classification(
    n_samples=2000, n_features=8, weights=[0.88, 0.12], random_state=42
)

# Eğitim ve test bölünmesi
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
    random_state=42
)

# Basit lojistik regresyon modeli eğitimi
model = LogisticRegression(max_iter=500)
model.fit(xEgitim, yEgitim)
tahminEtiketleri = model.predict(xTest)

# Karmaşıklık matrisini hesapla: satır=gerçek, sütun=tahmin
karmasiklikMatrisi = confusion_matrix(yTest, tahminEtiketleri)
gercekNegatif, yanlisPozitif, yanlisNegatif, gercekPozitif = karmasiklikMatrisi.ravel()

print(f"Gerçek Negatif (TN): {gercekNegatif}")
print(f"Yanlış Pozitif (FP): {yanlisPozitif}")
print(f"Yanlış Negatif (FN): {yanlisNegatif}")
print(f"Gerçek Pozitif (TP): {gercekPozitif}")
# Çıktı:
# Gerçek Negatif (TN): 424
# Yanlış Pozitif (FP): 14
# Yanlış Negatif (FN): 24
# Gerçek Pozitif (TP): 38