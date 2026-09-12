import random
from pathlib import Path
import pandas as pd

# Veri yolu işletim sisteminden bağımsız biçimde kurulmaktadır.
# Hedef sütunun bulunması eğitimden önce doğrulanmaktadır.
# Hata mesajı kullanıcıya eksik adımı açıkça bildirir.
def telco_verisini_yukle(dosya_yolu: Path) -> pd.DataFrame:
    if not dosya_yolu.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {dosya_yolu}")

    veri_cercevesi = pd.read_csv(dosya_yolu)
    if "Churn" not in veri_cercevesi.columns:
        raise ValueError("Veride 'Churn' hedef sütunu bulunmalıdır.")

    return veri_cercevesi

def veri_ozeti_yazdir(veri_cercevesi: pd.DataFrame) -> None:
    churn_orani = (veri_cercevesi["Churn"] == "Yes").mean()
    print(f"Satır sayısı: {len(veri_cercevesi)}")
    print(f"Eksik hücre sayısı: {veri_cercevesi.isna().sum().sum()}")
    print(f"Churn oranı: %{churn_orani * 100:.1f}")

# Örnek veri dosyası eğitim amaçlı sentetik biçimde üretilir.
rastgele = random.Random(42)
gecici_dosya = Path("telco_ornek.csv")
with gecici_dosya.open("w", encoding="utf-8", newline="") as dosya:
    dosya.write("customerID,Churn\n")
    for i in range(7043):
        durum = "Yes" if rastgele.random() < 0.265 else "No"
        dosya.write(f"C-{i:05d},{durum}\n")

veri_cercevesi = telco_verisini_yukle(gecici_dosya)
veri_ozeti_yazdir(veri_cercevesi)