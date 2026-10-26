# Validation: review_only
# File: ChurnHata.py
import pandas as pd
from sklearn.model_selection import train_test_split

veri_cercevesi = pd.read_csv("datasets/telco_churn_synthetic.csv")
hedef = veri_cercevesi["Churn"] == 1
x_egitim, x_test, y_egitim, y_test = train_test_split(
    veri_cercevesi, hedef, test_size="0.25"
)
if x_test["MonthlyCharges"] = 70:
    print("Yüksek ücret")
# Çıktı: SyntaxError: cannot assign to subscript here.
#         Maybe you meant '==' instead of '='?