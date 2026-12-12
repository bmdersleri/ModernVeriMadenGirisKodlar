"""Modern Veri Madenciligine Giris - sentetik Telco aylik fatura (regresyon) veri kumesi ureteci.

Gercek bir musteri verisi kullanilmaz; tum degerler kurgusaldir. Veri, regresyon
bolumunde (ch06b) OLS, artik analizi, polinom regresyon, ridge/lasso ve regresyon
agaclarini gostermek icin bilerek su ozelliklerle uretilir:

- Es olmayan varyans: gurultunun standart sapmasi beklenen fatura ile artar.
- Egrisel iliski: fatura, DataUsageGB'ye gore ikinci dereceden (konveks) bagimlidir.
- Coklu baglanti: NumServices, tenure ile guclu iliskilidir (VIF > 5).

Uretim modeli (tutar TL/ay):
    MonthlyCharges = 110 + kontrat + internet + 0.05 * CallMinutes
                     + 4 * NumServices - 0.5 * tenure
                     + 0.5 * DataUsageGB + 0.09 * DataUsageGB^2 + e
    e ~ N(0, (6 + 0.12 * beklenen_fatura)^2)   (beklenen_fatura = e'siz kisim)
Fatura 50 TL altina inmez (taban), tutarlar 2 ondaliga yuvarlanir.

Calistirmak icin: uv run python datasets/generate_telco_regresyon.py
(CSV, betigin yanina LF satir sonu ve UTF-8 ile yazilir.)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACTS = ["Month-to-month", "One year", "Two year"]
CONTRACT_P = [0.55, 0.25, 0.20]
CONTRACT_EK = {"Month-to-month": 0.0, "One year": -25.0, "Two year": -45.0}
INTERNET = ["DSL", "Fiber optic", "No"]
INTERNET_P = [0.35, 0.45, 0.20]
INTERNET_EK = {"DSL": 40.0, "Fiber optic": 95.0, "No": 0.0}

CSV_ADI = "telco_fatura_regresyon.csv"
TABAN_FATURA = 50.0


def uret(n: int = 1500, tohum: int = 42) -> pd.DataFrame:
    """Sentetik aylik fatura veri kumesini uretir (ayni tohum -> ayni cikti)."""
    rng = np.random.default_rng(tohum)

    tenure = rng.integers(1, 73, size=n)
    contract = rng.choice(CONTRACTS, size=n, p=CONTRACT_P)
    internet = rng.choice(INTERNET, size=n, p=INTERNET_P)

    # Veri kullanimi: internet yoksa 0'a yakin, varsa saga carpik (gamma).
    kullanim = rng.gamma(shape=3.0, scale=9.0, size=n)
    kullanim = np.where(internet == "No", rng.gamma(1.5, 1.0, size=n), kullanim)
    data_usage = np.clip(kullanim, 0.0, 70.0).round(1)

    call_minutes = np.clip(rng.normal(300.0, 110.0, size=n), 0.0, None).round(0).astype(int)

    # Coklu baglanti: hizmet sayisi kidemle birlikte artar (tenure ile r ~ 0.9).
    num_services = np.clip(np.round(1.0 + tenure / 12.0 + rng.normal(0.0, 0.5, size=n)), 1, 8).astype(int)

    beklenen = (
        110.0
        + np.array([CONTRACT_EK[c] for c in contract])
        + np.array([INTERNET_EK[i] for i in internet])
        + 0.05 * call_minutes
        + 4.0 * num_services
        - 0.5 * tenure
        + 0.5 * data_usage
        + 0.09 * data_usage**2
    )
    # Es olmayan varyans: gurultu beklenen faturayla orantili buyur.
    sigma = 6.0 + 0.12 * beklenen
    monthly = np.clip(beklenen + rng.normal(0.0, 1.0, size=n) * sigma, TABAN_FATURA, None).round(2)

    return pd.DataFrame(
        {
            "DataUsageGB": data_usage,
            "CallMinutes": call_minutes,
            "NumServices": num_services,
            "Contract": contract,
            "InternetService": internet,
            "tenure": tenure,
            "MonthlyCharges": monthly,
        }
    )


def uret_ve_kaydet(cikti_dizini: Path) -> None:
    df = uret()
    yol = cikti_dizini / CSV_ADI
    df.to_csv(yol, index=False, lineterminator="\n", encoding="utf-8")
    sha256 = hashlib.sha256(yol.read_bytes()).hexdigest()
    print(f"{yol.name}: {len(df)} satir, sha256={sha256}")


if __name__ == "__main__":
    uret_ve_kaydet(Path(__file__).parent)
