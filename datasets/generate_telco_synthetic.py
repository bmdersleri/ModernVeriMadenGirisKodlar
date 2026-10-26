"""Modern Veri Madenciligine Giris - sentetik Telco Churn veri kumesi ureteci.

Gercek bir musteri veri kaynagi kullanilmiyor: lisans belirsizligi (bkz.
registry.yaml gecmisi) ve tekrar uretilebilirlik nedeniyle, kitaptaki tum
Telco Churn ornekleri bu script ile uretilen sentetik, kurgusal veriye
dayanir. Sema (kolon adlari) yaygin acik Telco Churn veri kumelerine
benzetilmistir; degerlerin kendisi tamamen uydurmadir.

Iki dosya uretilir:
  - telco_churn_synthetic.csv        (~%27 churn orani; app_a ve ch07'de kullanilir)
  - telco_churn_synthetic_severe.csv (~%6-7 churn orani; ch11'de siddetli
    sinif dengesizligi ornegi icin kullanilir)

Calistirmak icin: uv run python datasets/generate_telco_synthetic.py
(bookmaker sanal ortaminda numpy/pandas hazir bulunur.)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACTS = ["Month-to-month", "One year", "Two year"]
CONTRACT_P = [0.55, 0.25, 0.20]
INTERNET = ["DSL", "Fiber optic", "No"]
INTERNET_P = [0.35, 0.45, 0.20]


def _uret(n: int, seed: int, hedef_churn_orani: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, size=n)
    contract = rng.choice(CONTRACTS, size=n, p=CONTRACT_P)
    internet = rng.choice(INTERNET, size=n, p=INTERNET_P)
    teknik_destek = rng.choice(["Yes", "No"], size=n, p=[0.45, 0.55])

    temel_ucret = rng.normal(65, 20, size=n)
    internet_ek = np.select(
        [internet == "Fiber optic", internet == "DSL", internet == "No"],
        [25.0, 10.0, -15.0],
    )
    monthly_charges = np.clip(temel_ucret + internet_ek, 18.0, 120.0).round(2)
    total_charges = np.clip(
        monthly_charges * tenure + rng.normal(0, 40, size=n), 18.0, None
    ).round(2)

    contract_katkisi = np.select(
        [contract == "Month-to-month", contract == "One year", contract == "Two year"],
        [1.2, 0.1, -1.0],
    )
    internet_katkisi = np.select(
        [internet == "Fiber optic", internet == "DSL", internet == "No"],
        [0.4, 0.0, -0.3],
    )
    destek_katkisi = np.where(teknik_destek == "No", 0.5, -0.3)
    tenure_katkisi = -0.03 * tenure
    ucret_katkisi = 0.01 * (monthly_charges - 65)
    gurultu = rng.normal(0, 0.6, size=n)

    logit_ham = (
        contract_katkisi
        + internet_katkisi
        + destek_katkisi
        + tenure_katkisi
        + ucret_katkisi
        + gurultu
    )

    # Hedef churn oranini yakalamak icin kesisim terimini ikili aramayla kalibre et.
    def _churn_orani(kesisim: float) -> float:
        olasilik = 1.0 / (1.0 + np.exp(-(logit_ham + kesisim)))
        return float((rng_sabit.random(n) < olasilik).mean())

    rng_sabit = np.random.default_rng(seed + 1)
    alt, ust = -6.0, 6.0
    for _ in range(60):
        orta = (alt + ust) / 2
        if _churn_orani(orta) < hedef_churn_orani:
            alt = orta
        else:
            ust = orta
    kesisim = (alt + ust) / 2

    olasilik = 1.0 / (1.0 + np.exp(-(logit_ham + kesisim)))
    churn_ikili = (np.random.default_rng(seed + 2).random(n) < olasilik).astype(int)
    churn = np.where(churn_ikili == 1, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": [f"C{i:05d}" for i in range(1, n + 1)],
            "tenure": tenure,
            "Contract": contract,
            "InternetService": internet,
            "TeknikDestek": teknik_destek,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )


def uret_ve_kaydet(cikti_dizini: Path) -> None:
    ana = _uret(n=2000, seed=42, hedef_churn_orani=0.27)
    siddetli = _uret(n=2000, seed=142, hedef_churn_orani=0.065)

    ana_yol = cikti_dizini / "telco_churn_synthetic.csv"
    siddetli_yol = cikti_dizini / "telco_churn_synthetic_severe.csv"

    ana.to_csv(ana_yol, index=False)
    siddetli.to_csv(siddetli_yol, index=False)

    for yol, df in [(ana_yol, ana), (siddetli_yol, siddetli)]:
        churn_orani = (df["Churn"] == "Yes").mean()
        sha256 = hashlib.sha256(yol.read_bytes()).hexdigest()
        print(f"{yol.name}: {len(df)} satir, churn orani %{churn_orani * 100:.1f}, sha256={sha256}")


if __name__ == "__main__":
    uret_ve_kaydet(Path(__file__).parent)
