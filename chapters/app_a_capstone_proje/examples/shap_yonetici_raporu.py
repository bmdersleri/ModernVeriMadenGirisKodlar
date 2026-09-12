from pathlib import Path
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


# SHAP değerleri mutlak büyüklüğe göre özetlenir.
# En etkili değişkenler yönetici raporuna dönüştürülür.
# Rapor UTF-8 kodlamasıyla güvenli biçimde yazılır.
def yonetici_raporu_yaz(ozellik_adlari, shap_degerleri, rapor_yolu: Path):
    ortalama_etki = pd.Series(
        abs(shap_degerleri).mean(axis=0),
        index=ozellik_adlari,
    ).sort_values(ascending=False)

    rapor_satirlari = ["# Telco Churn XAI Raporu", "", "## En etkili etkenler"]
    for ozellik, etki in ortalama_etki.head(5).items():
        rapor_satirlari.append(f"- {ozellik}: ortalama etki {etki:.3f}")

    rapor_yolu.write_text("\n".join(rapor_satirlari), encoding="utf-8")
    print(f"Rapor oluşturuldu: {rapor_yolu}")

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
ozellik_adlari = ["tenure", "MonthlyCharges", "TotalCharges", "TeknikDestek"]
ozellikler = veri[ozellik_adlari].copy()
ozellikler["TeknikDestek"] = (ozellikler["TeknikDestek"] == "Yes").astype(int)
hedef = (veri["Churn"] == "Yes").astype(int)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(ozellikler, hedef)
aciklayici = shap.TreeExplainer(model)
aciklama = aciklayici(ozellikler)
shap_degerleri = aciklama.values
if shap_degerleri.ndim == 3:
    shap_degerleri = shap_degerleri[:, :, 1]

rapor_yolu = Path("xai_raporu.md")
yonetici_raporu_yaz(ozellik_adlari, shap_degerleri, rapor_yolu)
print(rapor_yolu.read_text(encoding="utf-8"))