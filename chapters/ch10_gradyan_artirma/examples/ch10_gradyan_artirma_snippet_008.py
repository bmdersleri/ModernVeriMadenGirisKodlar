# Dogru: learning_rate dusurulunce n_estimators de orantili artirilir
# ve erken durdurma (early_stopping_rounds) ile asiri ogrenme engellenir
# (egitimX/egitimY ve dogrulamaX/dogrulamaY: bu bolumdeki "Ogrenme oranının
#  etkisini gözlemlemek" ornegindeki (bolum10_kod04) train_test_split
#  cagrisinda tanimlanan egitim/dogrulama setleriyle aynidir)
model = XGBClassifier(
    n_estimators=2000, learning_rate=0.03, max_depth=6,
    early_stopping_rounds=50, eval_metric="logloss",
)
model.fit(egitimX, egitimY, eval_set=[(dogrulamaX, dogrulamaY)], verbose=False)
# Model, dogrulama skoru iyilesmeyi birakinca otomatik durur