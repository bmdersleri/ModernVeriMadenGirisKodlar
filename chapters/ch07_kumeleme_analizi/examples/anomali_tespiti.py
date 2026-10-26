# Dosya: 07_10_anomali_tespiti.py
# Amaç: DBSCAN gürültüsünü LocalOutlierFactor ve IsolationForest ile karşılaştırmak
import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

# DBSCAN örneğindeki veri: 200 hilal noktası + 10 aykırı nokta (indeks 200-209)
hilalVerisi, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
altSinir = hilalVerisi.min(axis=0) - 0.15
ustSinir = hilalVerisi.max(axis=0) + 0.15
aykiriNoktalar = np.random.RandomState(7).uniform(altSinir, ustSinir, size=(10, 2))
tumVeri = np.vstack([hilalVerisi, aykiriNoktalar])
olceklenmisVeri = StandardScaler().fit_transform(tumVeri)

# Üç yöntem de -1 ile "aykırı" işaretler; LOF ve IsolationForest'a DBSCAN'in
# bulduğu kadar (%5, yaklaşık 11 nokta) işaret bütçesi veriyoruz
isaretler = {
    "DBSCAN gürültüsü": DBSCAN(eps=0.3, min_samples=5).fit_predict(olceklenmisVeri),
    "LocalOutlierFactor": LocalOutlierFactor(
        n_neighbors=10, contamination=0.05).fit_predict(olceklenmisVeri),
    "IsolationForest": IsolationForest(
        contamination=0.05, random_state=42).fit_predict(olceklenmisVeri),
}
for yontem, etiket in isaretler.items():
    aykiriMi = etiket == -1
    yakalanan = (np.flatnonzero(aykiriMi[200:])).tolist()
    print(f"{yontem:<19} işaretlenen: {aykiriMi.sum():>2}, "
          f"10 aykırıdan yakalanan: {len(yakalanan)} {yakalanan}")