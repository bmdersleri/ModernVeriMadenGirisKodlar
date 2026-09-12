from pathlib import Path

import optuna
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' datasets/ altında bulunamadı.")


# Her deneme yalnızca eğitim verisinden öğrenir.
# Doğrulama olasılıkları PR-AUC ile puanlanır.
# random_state tekrar üretilebilir sonuçlar için sabittir.
def amac_fonksiyonu(deneme, x_egitim, y_egitim, x_dogrulama, y_dogrulama):
    model = XGBClassifier(
        n_estimators=deneme.suggest_int("n_estimators", 100, 400),
        max_depth=deneme.suggest_int("max_depth", 3, 8),
        learning_rate=deneme.suggest_float("learning_rate", 0.02, 0.20),
        subsample=deneme.suggest_float("subsample", 0.70, 1.00),
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(x_egitim, y_egitim)
    olasiliklar = model.predict_proba(x_dogrulama)[:, 1]
    return average_precision_score(y_dogrulama, olasiliklar)

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef_dizisi = (veri["Churn"] == "Yes").astype(int)
sayisal = veri[["tenure", "MonthlyCharges", "TotalCharges"]]
kategorik = pd.get_dummies(veri[["Contract", "InternetService"]], drop_first=True)
ozellik_matrisi = pd.concat([sayisal, kategorik], axis=1)

x_egitim, x_dogrulama, y_egitim, y_dogrulama = train_test_split(
    ozellik_matrisi, hedef_dizisi, test_size=0.3, stratify=hedef_dizisi, random_state=42
)

calisma = optuna.create_study(direction="maximize")
calisma.optimize(
    lambda deneme: amac_fonksiyonu(
        deneme, x_egitim, y_egitim, x_dogrulama, y_dogrulama
    ),
    n_trials=5,
)
print(f"En iyi PR-AUC: {calisma.best_value:.3f}")