import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression

# Sentetik churn veri seti: 8 öznitelik, ikili hedef değişken
rastgeleUretici = np.random.default_rng(3)
ornekSayisi = 400
oznitelikCercevesi = pd.DataFrame({
    "aylikUcret": rastgeleUretici.normal(70, 20, ornekSayisi),
    "toplamUcret": rastgeleUretici.normal(2000, 800, ornekSayisi),
    "hizmetSayisi": rastgeleUretici.integers(1, 9, ornekSayisi),
    "musteriKidemAy": rastgeleUretici.integers(1, 60, ornekSayisi),
    "sabitDeger": np.ones(ornekSayisi),  # varyansı sıfır, hiç bilgi taşımıyor
    "gurultuluOznitelik": rastgeleUretici.normal(0, 1, ornekSayisi),  # rastgele gürültü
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
print("Varyans eşiğinden geçen sütunlar:", list(varyansSecilenSutunlar))
# Çıktı: Varyans eşiğinden geçen sütunlar: ['aylikUcret', 'toplamUcret', 'hizmetSayisi',
#        'musteriKidemAy', 'gurultuluOznitelik', 'destekTaleplerinSayisi',
#        'odemeGecikmesi']

# 2) Filtre yöntemi - SelectKBest: hedefle istatistiksel ilişkisi en güçlü 4 sütun
enIyiSecici = SelectKBest(score_func=f_classif, k=4)
enIyiSecici.fit(oznitelikCercevesi, churnHedefi)
kBestSecilenSutunlar = oznitelikCercevesi.columns[enIyiSecici.get_support()]
print("SelectKBest ile seçilen 4 sütun:", list(kBestSecilenSutunlar))
# Çıktı: SelectKBest ile seçilen 4 sütun: ['hizmetSayisi', 'musteriKidemAy',
#        'destekTaleplerinSayisi', 'odemeGecikmesi']

# 3) Sarmalayıcı yöntem - RFE: lojistik regresyon modeliyle adım adım eleme
lojistikModel = LogisticRegression(max_iter=1000)
rfeSecici = RFE(estimator=lojistikModel, n_features_to_select=4)
rfeSecici.fit(oznitelikCercevesi, churnHedefi)
rfeSecilenSutunlar = oznitelikCercevesi.columns[rfeSecici.get_support()]
print("RFE ile seçilen 4 sütun:", list(rfeSecilenSutunlar))
# Çıktı: RFE ile seçilen 4 sütun: ['musteriKidemAy', 'gurultuluOznitelik',
#        'destekTaleplerinSayisi', 'odemeGecikmesi']