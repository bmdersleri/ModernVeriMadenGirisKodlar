from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SAYISAL = ["tenure", "MonthlyCharges", "TotalCharges"]
KATEGORIK = ["Contract", "InternetService", "TeknikDestek"]
ESIK = 0.20  # appA_kod08'in eğitim OOF olasılıklarıyla seçtiği eşik


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


def psi(beklenen, gozlenen, bolme: int = 10, eps: float = 1e-4) -> float:
    # Sınırlar eğitim dağılımının ondalıklarıdır; uçlar sonsuza açılır.
    sinirlar = np.quantile(beklenen, np.linspace(0, 1, bolme + 1))
    sinirlar[0], sinirlar[-1] = -np.inf, np.inf
    p = np.histogram(beklenen, sinirlar)[0] / len(beklenen)
    q = np.histogram(gozlenen, sinirlar)[0] / len(gozlenen)
    q = np.where(q > 0, q, eps)  # boş bölmede q yerine ε (Bölüm 14 kuralı)
    return float(np.sum((q - p) * np.log(q / p)))


veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
x_egitim, x_test, y_egitim, y_test = train_test_split(
    veri[SAYISAL + KATEGORIK], hedef, test_size=0.25, stratify=hedef,
    random_state=42,
)
on_isleme = ColumnTransformer([
    ("sayisal", StandardScaler(), SAYISAL),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
])
model = Pipeline([("on_isleme", on_isleme),
                  ("model", LogisticRegression(max_iter=1000))])
model.fit(x_egitim, y_egitim)

# 1) Adillik: veride korunan özellik yok; sözleşme türü vekil (proxy) değişkendir.
karar = model.predict_proba(x_test)[:, 1] >= ESIK
grup = np.where(x_test["Contract"] == "Month-to-month", "Aylık", "Taahhütlü")
tablo = pd.DataFrame({"grup": grup, "karar": karar, "gercek": y_test.to_numpy()})
ayrilanlar = tablo[tablo["gercek"] == 1]
ozet = pd.DataFrame({
    "n": tablo.groupby("grup").size(),
    "pozitif_karar_orani": tablo.groupby("grup")["karar"].mean(),
    "dogru_pozitif_orani": ayrilanlar.groupby("grup")["karar"].mean(),
})
print(ozet.round(3))
fark = ozet.max() - ozet.min()
print(f"Δ_DP = {fark['pozitif_karar_orani']:.3f}, "
      f"Δ_EO = {fark['dogru_pozitif_orani']:.3f}")

# 2) Kayma: sonraki ayın partisini, %15 fiyat artışıyla benzetiyoruz.
yeni_parti = x_test.copy()
yeni_parti["MonthlyCharges"] = yeni_parti["MonthlyCharges"] * 1.15
skor_egitim = model.predict_proba(x_egitim)[:, 1]
skor_yeni = model.predict_proba(yeni_parti)[:, 1]
olcumler = {
    "tenure": psi(x_egitim["tenure"], yeni_parti["tenure"]),
    "MonthlyCharges": psi(x_egitim["MonthlyCharges"], yeni_parti["MonthlyCharges"]),
    "churn skoru": psi(skor_egitim, skor_yeni),
}
for ad, deger in olcumler.items():
    durum = "kararlı" if deger < 0.1 else "izle" if deger <= 0.25 else "müdahale et"
    print(f"PSI {ad:<15} {deger:.3f}  {durum}")