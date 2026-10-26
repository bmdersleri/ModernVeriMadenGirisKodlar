from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SAYISAL = ["tenure", "MonthlyCharges", "TotalCharges"]
KATEGORIK = ["Contract", "InternetService", "TeknikDestek"]
KAMPANYA_MALIYETI, KURTARMA_DEGERI = 35.0, 180.0


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


# Veri, datasets/generate_telco_synthetic.py ile üretilen sentetik Telco
# Churn dosyasından okunur (bkz. datasets/registry.yaml).
def veriyi_hazirla() -> tuple[pd.DataFrame, pd.Series]:
    veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
    hedef = (veri["Churn"] == "Yes").astype(int).rename("Churn")
    return veri[SAYISAL + KATEGORIK], hedef


def model_olustur() -> Pipeline:
    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), SAYISAL),
        ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
    ])
    return Pipeline([("on_isleme", on_isleme),
                     ("model", LogisticRegression(max_iter=1000))])


def net_deger(y, olasiliklar, esik: float) -> float:
    secilen = olasiliklar >= esik
    dogru = (secilen & (y.to_numpy() == 1)).sum()
    return dogru * KURTARMA_DEGERI - secilen.sum() * KAMPANYA_MALIYETI


# Eşik, eğitim kümesinin kat dışı (OOF) olasılıklarında seçilir.
def esik_sec(model, x_egitim, y_egitim) -> float:
    katlar = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(model, x_egitim, y_egitim, cv=katlar,
                            method="predict_proba")[:, 1]
    adaylar = np.round(np.arange(0.10, 0.71, 0.05), 2)
    degerler = [net_deger(y_egitim, oof, e) for e in adaylar]
    return float(adaylar[int(np.argmax(degerler))])


def yonetici_ozeti_olustur(y_test, olasiliklar, esik: float) -> str:
    secilen = olasiliklar >= esik
    return (
        "# Yönetici Özeti\n\n"
        f"- Test PR-AUC: {average_precision_score(y_test, olasiliklar):.3f}\n"
        f"- Karar eşiği (eğitim OOF ile seçildi): {esik:.2f}\n"
        f"- Öncelikli müşteri: {secilen.sum()} / {len(y_test)}, "
        f"gerçek ayrılan: {(secilen & (y_test.to_numpy() == 1)).sum()}\n"
        f"- Tahmini net değer: {net_deger(y_test, olasiliklar, esik):.0f} TL\n"
        "- Öneri: Riskli müşteriler için insan onaylı teklif süreci "
        "başlatılmalıdır.\n"
    )


def main() -> None:
    ozellikler, hedef = veriyi_hazirla()
    x_egitim, x_test, y_egitim, y_test = train_test_split(
        ozellikler, hedef, test_size=0.25, stratify=hedef, random_state=42
    )
    model = model_olustur()
    esik = esik_sec(model, x_egitim, y_egitim)
    model.fit(x_egitim, y_egitim)
    olasiliklar = model.predict_proba(x_test)[:, 1]  # Test yalnızca burada.
    rapor = yonetici_ozeti_olustur(y_test, olasiliklar, esik)
    Path("yonetici_ozeti.md").write_text(rapor, encoding="utf-8")
    print(f"Eğitim: {len(x_egitim)}, test: {len(x_test)} müşteri")
    print(rapor)


if __name__ == "__main__":
    main()