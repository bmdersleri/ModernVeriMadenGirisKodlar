from pathlib import Path

import pandas as pd


# Veri yolu işletim sisteminden bağımsız biçimde kurulur; dosya, bulunulan
# klasörden başlayıp üst klasörlere doğru datasets/ altında aranır.
def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


# Hedef sütunun bulunması eğitimden önce doğrulanır.
def telco_verisini_yukle(dosya_yolu: Path) -> pd.DataFrame:
    veri_cercevesi = pd.read_csv(dosya_yolu)
    if "Churn" not in veri_cercevesi.columns:
        raise ValueError("Veride 'Churn' hedef sütunu bulunmalıdır.")
    return veri_cercevesi


def veri_ozeti_yazdir(veri_cercevesi: pd.DataFrame) -> None:
    churn_orani = (veri_cercevesi["Churn"] == "Yes").mean()
    print(f"Satır sayısı: {len(veri_cercevesi)}")
    print(f"Sütun sayısı: {veri_cercevesi.shape[1]}")
    print(f"Eksik hücre sayısı: {veri_cercevesi.isna().sum().sum()}")
    print(f"Churn oranı: %{churn_orani * 100:.1f}")


# Kitabın kayıtlı sentetik veri kümesi (bkz. datasets/registry.yaml).
veri_cercevesi = telco_verisini_yukle(veri_yolunu_bul("telco_churn_synthetic.csv"))
veri_ozeti_yazdir(veri_cercevesi)