import random
import pandas as pd

# Sözleşme türüne göre churn oranı hesaplanır.
# Yüzde değeri yöneticinin okuyabileceği biçime çevrilir.
# En yüksek riskli grup ayrıca gösterilir.
def riskli_grubu_bul(veri_cercevesi: pd.DataFrame) -> pd.Series:
    oranlar = veri_cercevesi.groupby("Contract")["Churn"].apply(
        lambda churn_degeri: (churn_degeri == "Yes").mean()
    )
    print((oranlar * 100).round(1))
    print(f"En riskli grup: {oranlar.idxmax()}")
    return oranlar

rastgele = random.Random(42)
sozlesmeler = ["Month-to-month", "One year", "Two year"]
agirliklar = [0.55, 0.25, 0.20]
churn_olasiliklari = {"Month-to-month": 0.43, "One year": 0.11, "Two year": 0.03}
kayitlar = []
for _ in range(2000):
    sozlesme = rastgele.choices(sozlesmeler, weights=agirliklar)[0]
    churn = "Yes" if rastgele.random() < churn_olasiliklari[sozlesme] else "No"
    kayitlar.append({"Contract": sozlesme, "Churn": churn})
veri_cercevesi = pd.DataFrame(kayitlar)
riskli_grubu_bul(veri_cercevesi)