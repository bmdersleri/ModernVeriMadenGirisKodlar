# File: OrtamDogrulamaUygulamasi.py
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import sys
import pandas as pd


@dataclass
class OrtamRaporu:
    """Kurulum denetiminin özet sonucunu taşır."""

    python_surumu: str
    yorumlayici_yolu: str
    eksik_paketler: list[str]


def paket_surumu_getir(paket_adi: str) -> str | None:
    """Paketi bulur; bulunamazsa None döndürür."""
    try:
        return version(paket_adi)
    except PackageNotFoundError:
        return None


def ortam_raporu_olustur() -> OrtamRaporu:
    """Python sürümünü ve zorunlu paketleri denetler."""
    zorunlu_paketler = ["pandas", "numpy", "scikit-learn"]
    eksik_paketler = []

    # Her paket için sürüm bilgisi güvenli biçimde sorgulanır.
    for paket_adi in zorunlu_paketler:
        paket_surumu = paket_surumu_getir(paket_adi)
        if paket_surumu is None:
            eksik_paketler.append(paket_adi)
        else:
            print(f"{paket_adi}: {paket_surumu}")

    # Yorumlayıcı sürümü sayısal parçalardan okunur.
    python_surumu = (
        f"{sys.version_info.major}."
        f"{sys.version_info.minor}."
        f"{sys.version_info.micro}"
    )
    return OrtamRaporu(
        python_surumu=python_surumu,
        yorumlayici_yolu=sys.executable,
        eksik_paketler=eksik_paketler,
    )


def telco_ornek_verisini_dogrula() -> None:
    """Küçük Telco Churn tablosunda temel veri kontrolü yapar."""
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

    if (
        ortam_raporu.python_surumu.startswith("3.12")
        or ortam_raporu.python_surumu.startswith("3.13")
    ):
        print("Python sürümü uygundur.")
    else:
        print("Python 3.12+ kullanılması önerilir.")

    if ortam_raporu.eksik_paketler:
        eksik_liste = ", ".join(ortam_raporu.eksik_paketler)
        print(f"Eksik paketler: {eksik_liste}")
        print("Kurulum için: uv add " + eksik_liste)
        return

    telco_ornek_verisini_dogrula()
    print("\nOrtam doğrulaması başarıyla tamamlandı.")

# Çıktı: Paket sürümleri ve yorumlayıcı yolu raporlanır.
# Çıktı: Telco örnek veri özeti görüntülenir.
# Çıktı: Ortam doğrulaması başarıyla tamamlandı.

if __name__ == "__main__":
    ana_program()