# File: ChurnBoostingMiniApp.python
import time
import optuna
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


class ChurnBoostingPipeline:
    """Elif'in churn projesi icin uctan uca boosting karsilastirma hatti."""

    def __init__(self, ozellikMatrisi, hedefEtiket, random_state=42):
        self.egitimX, self.testX, self.egitimY, self.testY = train_test_split(
            ozellikMatrisi, hedefEtiket, test_size=0.2,
            stratify=hedefEtiket, random_state=random_state,
        )
        self.random_state = random_state
        self.enIyiParametreler = None
        self.enIyiModel = None

    def temelModelleriKarsilastir(self):
        # XGBoost ve LightGBM'i varsayilan-yakini parametrelerle karsilastirir
        modelSozlugu = {
            "XGBoost": XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                eval_metric="logloss", random_state=self.random_state,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                random_state=self.random_state, verbose=-1,
            ),
        }
        sonuclar = {}
        for ad, model in modelSozlugu.items():
            baslangic = time.time()
            model.fit(self.egitimX, self.egitimY)
            sure = time.time() - baslangic
            olasilik = model.predict_proba(self.testX)[:, 1]
            sonuclar[ad] = {
                "auc": roc_auc_score(self.testY, olasilik),
                "f1": f1_score(self.testY, model.predict(self.testX)),
                "sure": round(sure, 3),
            }
        return sonuclar

    def _hedefFonksiyon(self, trial):
        # Optuna deneme fonksiyonu: XGBoost hiperparametre uzayini tarar
        parametreler = {
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        model = XGBClassifier(
            eval_metric="logloss", random_state=self.random_state, **parametreler
        )
        return cross_val_score(
            model, self.egitimX, self.egitimY, scoring="roc_auc", cv=3
        ).mean()

    def optunaIleOptimizeEt(self, n_trials=20):
        calisma = optuna.create_study(direction="maximize")
        calisma.optimize(self._hedefFonksiyon, n_trials=n_trials)
        self.enIyiParametreler = calisma.best_params
        return calisma.best_params, calisma.best_value

    def enIyiModeliEgit(self):
        if self.enIyiParametreler is None:
            raise RuntimeError("Once optunaIleOptimizeEt() cagrilmali")
        self.enIyiModel = XGBClassifier(
            eval_metric="logloss", random_state=self.random_state,
            **self.enIyiParametreler,
        )
        self.enIyiModel.fit(self.egitimX, self.egitimY)
        olasilik = self.enIyiModel.predict_proba(self.testX)[:, 1]
        return roc_auc_score(self.testY, olasilik)


def ana():
    # Elif'in churn senaryosuna benzer, dengesizlige yakin sentetik veri
    ozellikMatrisi, hedefEtiket = make_classification(
        n_samples=3000, n_features=15, n_informative=8,
        weights=[0.75, 0.25], random_state=42,
    )

    hat = ChurnBoostingPipeline(ozellikMatrisi, hedefEtiket)

    print("--- Temel model karsilastirmasi ---")
    temelSonuclar = hat.temelModelleriKarsilastir()
    for ad, metrikler in temelSonuclar.items():
        print(f"{ad}: AUC={metrikler['auc']:.4f}, F1={metrikler['f1']:.4f}, "
              f"sure={metrikler['sure']}s")

    print("\n--- Optuna optimizasyonu ---")
    enIyiParametreler, enIyiCvSkoru = hat.optunaIleOptimizeEt(n_trials=20)
    print(f"En iyi CV AUC: {enIyiCvSkoru:.4f}")
    print(f"En iyi parametreler: {enIyiParametreler}")

    testAuc = hat.enIyiModeliEgit()
    print(f"\nOptimize edilmis modelin test AUC'si: {testAuc:.4f}")


if __name__ == "__main__":
    ana()

# Cikti:
# --- Temel model karsilastirmasi ---
# XGBoost: AUC=0.9749, F1=0.8662, sure=0.167s
# LightGBM: AUC=0.9705, F1=0.8531, sure=0.041s
#
# --- Optuna optimizasyonu ---
# En iyi CV AUC: 0.9551
# En iyi parametreler: {'max_depth': 7, 'learning_rate': 0.05294114400985171,
# 'n_estimators': 208, 'subsample': 0.842256023543204}
#
# Optimize edilmis modelin test AUC'si: 0.9760