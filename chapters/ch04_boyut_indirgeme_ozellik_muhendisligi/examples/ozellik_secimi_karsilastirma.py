import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Sentetik churn veri seti: 8 öznitelik, ikili hedef değişken
rastgeleUretici = np.random.default_rng(3)
ornekSayisi = 400
oznitelikCercevesi = pd.DataFrame({
    "aylikUcret": rastgeleUretici.normal(70, 20, ornekSayisi),
    "toplamUcret": rastgeleUretici.normal(2000, 800, ornekSayisi),
    "hizmetSayisi": rastgeleUretici.integers(1, 9, ornekSayisi),
    "musteriKidemAy": rastgeleUretici.integers(1, 60, ornekSayisi),
    "sabitDeger": np.ones(ornekSayisi),  # varyansı sıfır, hiç bilgi taşımıyor
    "gurultuluOznitelik": rastgeleUretici.normal(0, 1, ornekSayisi),  # saf gürültü
    "destekTaleplerinSayisi": rastgeleUretici.integers(0, 10, ornekSayisi),
    "odemeGecikmesi": rastgeleUretici.integers(0, 5, ornekSayisi),
})
# Hedef değişken, kıdem ve destek talepleriyle ilişkili kurgulanıyor
churnHedefi = (
    (oznitelikCercevesi["musteriKidemAy"] < 12).astype(int)
    | (oznitelikCercevesi["destekTaleplerinSayisi"] > 6).astype(int)
)

# 1) Filtre yöntemi - Varyans eşiği: sabit/neredeyse sabit sütunları eler
varyansFiltresi = VarianceThreshold(threshold=0.01)
varyansFiltresi.fit(oznitelikCercevesi)
varyansSecilenSutunlar = oznitelikCercevesi.columns[varyansFiltresi.get_support()]
elenenSutunlar = oznitelikCercevesi.columns[~varyansFiltresi.get_support()]
print("Varyans eşiğinin elediği sütunlar:", list(elenenSutunlar))
# Sonraki adımlar sabit sütunu elenmiş tabloyla çalışır
filtreliCerceve = oznitelikCercevesi[varyansSecilenSutunlar]

# 2) Filtre yöntemi - F-skoru: her sütunun hedefle tek başına ilişkisi
fSkorlari, _ = f_classif(filtreliCerceve, churnHedefi)
fSkorTablosu = pd.Series(fSkorlari, index=filtreliCerceve.columns)
print("F-skorları (büyükten küçüğe):")
print(fSkorTablosu.sort_values(ascending=False).round(2).to_string())

# İlk iki skor ile üçüncüsü arasında büyük bir boşluk var: k = 2
secilecekSayi = 2
enIyiSecici = SelectKBest(score_func=f_classif, k=secilecekSayi)
enIyiSecici.fit(filtreliCerceve, churnHedefi)
kBestSecilenSutunlar = filtreliCerceve.columns[enIyiSecici.get_support()]
print("SelectKBest ile seçilen sütunlar:", list(kBestSecilenSutunlar))

# 3) Sarmalayıcı yöntem - RFE: ölçekleme ve lojistik regresyon aynı Pipeline'da
rfeHatti = Pipeline([
    ("olcekleyici", StandardScaler()),
    ("rfe", RFE(
        estimator=LogisticRegression(max_iter=1000),
        n_features_to_select=secilecekSayi,
    )),
])
rfeHatti.fit(filtreliCerceve, churnHedefi)
rfeSecici = rfeHatti.named_steps["rfe"]
rfeSecilenSutunlar = filtreliCerceve.columns[rfeSecici.get_support()]
print("RFE ile seçilen sütunlar:", list(rfeSecilenSutunlar))

# RFE sırası: 1 = seçildi; sayı büyüdükçe sütun daha erken elendi
rfeSirasi = pd.Series(rfeSecici.ranking_, index=filtreliCerceve.columns)
print("RFE sırası:")
print(rfeSirasi.sort_values().to_string())