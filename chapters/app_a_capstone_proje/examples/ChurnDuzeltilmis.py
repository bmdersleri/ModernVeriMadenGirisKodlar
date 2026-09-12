# File: ChurnDuzeltilmis.python
import pandas as pd
from sklearn.model_selection import train_test_split

# Hedef sütunu açık biçimde ikili sayıya dönüştürülür.
# Churn sütunu özelliklerden çıkarılarak sızıntı önlenir.
# Sayısal test oranı ve doğru karşılaştırma işleci kullanılır.
veri_cercevesi = pd.read_csv("telco.csv")
hedef = (veri_cercevesi["Churn"] == "Yes").astype(int)
ozellikler = veri_cercevesi.drop(columns=["Churn"])

x_egitim, x_test, y_egitim, y_test = train_test_split(
    ozellikler, hedef, test_size=0.25, stratify=hedef, random_state=42
)

if x_test["MonthlyCharges"].mean() >= 70:
    print("Test grubunda ortalama aylık ücret yüksektir.")
# Çıktı: Test grubunda ortalama aylık ücret yüksektir.