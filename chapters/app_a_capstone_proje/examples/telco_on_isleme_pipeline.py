from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as DengesizPipeline

# Veri, gercek bir kaynaktan degil datasets/generate_telco_synthetic.py ile
# uretilen sentetik ama gercekci semali bir Telco Churn dosyasindan gelir.
def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")

# Sayısal ve kategorik sütunlar ayrı dönüşümlere ihtiyaç duyar.
# SMOTE yalnızca eğitim katmanında çalışacak pipeline içine konur.
# Test verisi, sentetik örnek üretilmeden değerlendirme için saklanır.
def pipeline_olustur(sayisal_sutunlar, kategorik_sutunlar, model):
    sayisal_islem = Pipeline([
        ("eksik_deger", SimpleImputer(strategy="median")),
        ("olcekleme", StandardScaler()),
    ])
    kategorik_islem = Pipeline([
        ("eksik_deger", SimpleImputer(strategy="most_frequent")),
        ("kodlama", OneHotEncoder(handle_unknown="ignore")),
    ])
    on_isleme = ColumnTransformer([
        ("sayisal", sayisal_islem, sayisal_sutunlar),
        ("kategorik", kategorik_islem, kategorik_sutunlar),
    ])
    return DengesizPipeline([
        ("on_isleme", on_isleme),
        ("smote", SMOTE(random_state=42)),
        ("model", model),
    ])

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef = (veri["Churn"] == "Yes").astype(int).rename("Churn")
ozellikler = veri[["tenure", "MonthlyCharges", "Contract"]]

x_egitim, x_test, y_egitim, y_test = train_test_split(
    ozellikler, hedef, test_size=0.25, stratify=hedef, random_state=42
)

boru_hatti = pipeline_olustur(
    ["tenure", "MonthlyCharges"], ["Contract"], RandomForestClassifier(random_state=42)
)
boru_hatti.fit(x_egitim, y_egitim)
print(f"Eğitim örnek sayısı: {len(x_egitim)}")
print("Pipeline, eğitim verisinde sızıntısız biçimde hazırlandı.")