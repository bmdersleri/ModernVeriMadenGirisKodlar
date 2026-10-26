from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


SAYISAL = ["tenure", "MonthlyCharges", "TotalCharges"]
KATEGORIK = ["Contract", "InternetService", "TeknikDestek"]


# Ön işleme ve model tek Pipeline içindedir; her katmanda yeniden fit edilir.
# SMOTE istenirse yalnızca eğitim katlarında çalışan bir adım olarak eklenir.
def pipeline_olustur(model, smote: bool = False) -> Pipeline:
    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), SAYISAL),
        ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
    ])
    adimlar = [("on_isleme", on_isleme)]
    if smote:
        adimlar.append(("smote", SMOTE(random_state=42)))
    adimlar.append(("model", model))
    return Pipeline(adimlar)


veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
x_egitim, x_test, y_egitim, y_test = train_test_split(
    veri[SAYISAL + KATEGORIK], hedef, test_size=0.25, stratify=hedef,
    random_state=42,
)
# Test kümesi burada kenara ayrılır ve son değerlendirmeye kadar kullanılmaz.
n_negatif, n_pozitif = (y_egitim == 0).sum(), (y_egitim == 1).sum()
agirlik = n_negatif / n_pozitif
print(f"Eğitim: {len(x_egitim)} müşteri ({n_pozitif} ayrılan), test: {len(x_test)}")
print(f"scale_pos_weight = {n_negatif} / {n_pozitif} = {agirlik:.2f}")

xgb_ayar = dict(n_estimators=200, max_depth=3, learning_rate=0.05,
                eval_metric="logloss", random_state=42)
adaylar = {
    "Lojistik regresyon": pipeline_olustur(LogisticRegression(max_iter=1000)),
    "XGBoost": pipeline_olustur(XGBClassifier(**xgb_ayar)),
    "XGBoost + scale_pos_weight": pipeline_olustur(
        XGBClassifier(scale_pos_weight=agirlik, **xgb_ayar)),
    "XGBoost + SMOTE": pipeline_olustur(XGBClassifier(**xgb_ayar), smote=True),
}
katlar = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for ad, boru_hatti in adaylar.items():
    puanlar = cross_val_score(boru_hatti, x_egitim, y_egitim, cv=katlar,
                              scoring="average_precision")
    print(f"{ad:<27} PR-AUC (5 kat): {puanlar.mean():.3f} ± {puanlar.std():.3f}")