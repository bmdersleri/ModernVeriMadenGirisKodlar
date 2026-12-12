# File: ChurnDuzeltilmis.py
import pandas as pd
from sklearn.model_selection import train_test_split

# Hedef sütunu açık biçimde ikili sayıya dönüştürülür.
# Churn ve kimlik sütunu özelliklerden çıkarılarak sızıntı önlenir.
# Sayısal test oranı ve tek değerli bir karşılaştırma kullanılır.
# Yol, kod deposunun kök klasöründen çalıştırıldığı varsayımıyla yazılmıştır.
veri_cercevesi = pd.read_csv("datasets/telco_churn_synthetic.csv")
hedef = (veri_cercevesi["Churn"] == "Yes").astype(int)
ozellikler = veri_cercevesi.drop(columns=["customerID", "Churn"])

x_egitim, x_test, y_egitim, y_test = train_test_split(
    ozellikler, hedef, test_size=0.25, stratify=hedef, random_state=42
)

ortalama_ucret = x_test["MonthlyCharges"].mean()
print(f"Test ortalama aylık ücret: {ortalama_ucret:.2f}")
if ortalama_ucret >= 70:
    print("Test grubunda ortalama aylık ücret yüksektir.")
# Çıktı:
# Test ortalama aylık ücret: 76.09
# Test grubunda ortalama aylık ücret yüksektir.