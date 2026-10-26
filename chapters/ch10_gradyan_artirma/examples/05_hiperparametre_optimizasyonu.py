import time
import optuna
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=800, n_features=15, n_informative=8, random_state=42
)
egitimX, testX, egitimY, testY = train_test_split(
    ozellikMatrisi, hedefEtiket, test_size=0.2, random_state=42
)

# --- GridSearchCV: küçük bir ızgara bile 2x2x2 = 8 kombinasyon demek ---
parametreIzgarasi = {
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 150],
}
gridBaslangic = time.time()
gridArama = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42),
    parametreIzgarasi, scoring="roc_auc", cv=3, n_jobs=1,
)
gridArama.fit(egitimX, egitimY)
gridSuresi = time.time() - gridBaslangic
print(f"GridSearch: en iyi AUC={gridArama.best_score_:.4f}, süre={gridSuresi:.1f} s")


# --- Optuna: önceki denemelere bakarak sıradaki denemeyi seçen arama ---
def hedefFonksiyon(trial):
    parametreler = {
        "max_depth": trial.suggest_int("max_depth", 3, 5),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.1, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 150),
    }
    model = XGBClassifier(eval_metric="logloss", random_state=42, **parametreler)
    return cross_val_score(model, egitimX, egitimY, scoring="roc_auc", cv=3).mean()


# TPE varsayılan olarak ilk 10 denemeyi rastgele seçer; 8 denemelik bütçede
# TPE hiç devreye girmezdi. Bu yüzden rastgele başlangıç 3 denemeye indirilir.
ornekleyici = optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
optunaBaslangic = time.time()
calisma = optuna.create_study(direction="maximize", sampler=ornekleyici)
calisma.optimize(hedefFonksiyon, n_trials=8)
optunaSuresi = time.time() - optunaBaslangic
print(f"Optuna: en iyi AUC={calisma.best_value:.4f}, süre={optunaSuresi:.1f} s")
print(f"GridSearch parametreleri: {gridArama.best_params_}")
optunaParametreleri = {
    ad: round(deger, 4) for ad, deger in calisma.best_params.items()
}
print(f"Optuna parametreleri: {optunaParametreleri}")