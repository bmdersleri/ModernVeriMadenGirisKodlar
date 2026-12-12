# File: ortam_dogrulama.py
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import sys

# Dağıtım adı (uv add ile yazılan) -> modül adı (import ile yazılan).
ZORUNLU_PAKETLER = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "imbalanced-learn": "imblearn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "optuna": "optuna",
    "shap": "shap",
    "lime": "lime",
    "mlxtend": "mlxtend",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "jupyterlab": "jupyterlab",
    "ipykernel": "ipykernel",
}


@dataclass
class OrtamRaporu:
    """Kurulum denetiminin özet sonucunu taşır."""

    python_surumu: str
    python_uygun: bool
    yorumlayici_yolu: str
    eksik_paketler: list[str]


def paket_surumu_getir(dagitim_adi: str, modul_adi: str) -> str | None:
    """Paket kuruluysa ve içe aktarılabiliyorsa sürümünü, değilse None döndürür."""
    try:
        paket_surumu = version(dagitim_adi)
        import_module(modul_adi)
    except (PackageNotFoundError, ImportError):
        return None
    return paket_surumu


def ortam_raporu_olustur() -> OrtamRaporu:
    """Python sürümünü ve kitabın bütün paketlerini denetler."""
    eksik_paketler = []

    # Her paket için sürüm okunur ve modül gerçekten içe aktarılır.
    for dagitim_adi, modul_adi in ZORUNLU_PAKETLER.items():
        paket_surumu = paket_surumu_getir(dagitim_adi, modul_adi)
        if paket_surumu is None:
            eksik_paketler.append(dagitim_adi)
        else:
            print(f"{dagitim_adi:<17}{paket_surumu}")

    # Sürüm, metin olarak değil sayısal demet olarak karşılaştırılır.
    surum = sys.version_info
    return OrtamRaporu(
        python_surumu=f"{surum.major}.{surum.minor}.{surum.micro}",
        python_uygun=sys.version_info >= (3, 12),
        yorumlayici_yolu=sys.executable,
        eksik_paketler=eksik_paketler,
    )


def telco_ornek_verisini_dogrula() -> None:
    """Küçük Telco Churn tablosunda temel veri kontrolü yapar."""
    import pandas as pd

    # Sözlük, gerçek veri setinden önce kullanılan güvenli mini örnektir.
    telco_verisi = {
        "musteri_no": [201, 202, 203, 204],
        "aylik_ucret": [45.0, 89.5, 65.0, 110.0],
        "ayrildi_mi": [0, 1, 0, 1],
    }
    # Veri çerçevesi tablo işlemleri için oluşturulur.
    telco_cercevesi = pd.DataFrame(telco_verisi)
    # Hedef değişkenin ikili yapısı doğrulanır.
    hedef_gecerli_mi = telco_cercevesi["ayrildi_mi"].isin([0, 1]).all()

    print("\nTelco örnek veri özeti:")
    print(telco_cercevesi.describe().round(2))
    print(f"Hedef değişken geçerli mi? {hedef_gecerli_mi}")


def ana_program() -> None:
    """Bütün ortam denetimlerini sırayla yürütür."""
    ortam_raporu = ortam_raporu_olustur()
    print(f"\nPython sürümü: {ortam_raporu.python_surumu}")
    print(f"Yorumlayıcı yolu: {ortam_raporu.yorumlayici_yolu}")

    if ortam_raporu.python_uygun:
        print("Python sürümü uygundur (3.12 veya üstü).")
    else:
        print("Python 3.12 veya üstü gerekir: uv python install 3.13")

    if ortam_raporu.eksik_paketler:
        eksik_liste = " ".join(ortam_raporu.eksik_paketler)
        print(f"Eksik paketler: {eksik_liste}")
        print(f"Kurulum için: uv add {eksik_liste}")
        return

    telco_ornek_verisini_dogrula()
    print("\nOrtam doğrulaması başarıyla tamamlandı.")


if __name__ == "__main__":
    ana_program()