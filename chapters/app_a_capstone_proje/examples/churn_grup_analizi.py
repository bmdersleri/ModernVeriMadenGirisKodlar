from pathlib import Path

import pandas as pd


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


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


veri_cercevesi = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
riskli_grubu_bul(veri_cercevesi)