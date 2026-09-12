from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


# Bu dosya bütünleşik mini uygulamadır.
# Gerçek projede ön işleme pipeline içine taşınmalıdır.
# Veri, datasets/generate_telco_synthetic.py ile üretilen sentetik Telco
# Churn dosyasından okunur (bkz. datasets/registry.yaml).
def veriyi_hazirla() -> tuple[pd.DataFrame, pd.Series]:
    veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
    hedef = (veri["Churn"] == "Yes").astype(int).rename("Churn")
    sayisal = veri[["tenure", "MonthlyCharges", "TotalCharges"]]
    kategorik = pd.get_dummies(
        veri[["Contract", "InternetService", "TeknikDestek"]], drop_first=True
    )
    ozellikler = pd.concat([sayisal, kategorik], axis=1)
    return ozellikler, hedef

def modeli_egit(ozellikler: pd.DataFrame, hedef: pd.Series):
    x_egitim, x_test, y_egitim, y_test = train_test_split(
        ozellikler, hedef, test_size=0.25, stratify=hedef, random_state=42
    )
    sinif_orani = (y_egitim == 0).sum() / (y_egitim == 1).sum()
    model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=sinif_orani,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(x_egitim, y_egitim)
    olasiliklar = model.predict_proba(x_test)[:, 1]
    return model, x_test, y_test, olasiliklar

def yonetici_ozeti_olustur(y_test, olasiliklar) -> str:
    pr_auc = average_precision_score(y_test, olasiliklar)
    riskli_sayi = int((olasiliklar >= 0.55).sum())
    return (
        "# Yönetici Özeti\n\n"
        f"- PR-AUC: {pr_auc:.3f}\n"
        f"- Öncelikli müşteri sayısı: {riskli_sayi}\n"
        "- Öneri: Riskli müşteriler için insan onaylı teklif süreci başlatılmalıdır.\n"
    )

def main() -> None:
    ozellikler, hedef = veriyi_hazirla()
    _, x_test, y_test, olasiliklar = modeli_egit(ozellikler, hedef)
    rapor = yonetici_ozeti_olustur(y_test, olasiliklar)

    rapor_yolu = Path("yonetici_ozeti.md")
    rapor_yolu.write_text(rapor, encoding="utf-8")

    print(f"Test müşteri sayısı: {len(x_test)}")
    print(rapor)

if __name__ == "__main__":
    main()