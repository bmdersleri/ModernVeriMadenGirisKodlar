from sklearn.datasets import make_classification
from lightgbm import LGBMClassifier

# bolum10_kod03'teki 20.000 gözlemlik veri
ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=20000, n_features=20, n_informative=10, random_state=42
)


def agacOzeti(maxDepth, numLeaves):
    # İlk 10 ağacın en büyük yaprak sayısı ve derinliği
    model = LGBMClassifier(
        n_estimators=10, max_depth=maxDepth, num_leaves=numLeaves,
        random_state=42, verbose=-1,
    ).fit(ozellikMatrisi, hedefEtiket)
    agaclar = model.booster_.trees_to_dataframe()
    yapraklar = agaclar[agaclar["left_child"].isna()]
    enCokYaprak = yapraklar.groupby("tree_index").size().max()
    enDerin = yapraklar["node_depth"].max() - 1  # kök düğüm derinliği 1 sayılır
    print(f"max_depth={maxDepth:>2}, num_leaves={numLeaves:>3} -> "
          f"en çok {enCokYaprak} yaprak, derinlik {enDerin}")


agacOzeti(-1, 500)  # Yanlış: derinlik sınırı yok, ağaç çok derinleşir
agacOzeti(5, 500)   # Yanlış: 500 ölü bir ayar, LightGBM 2^5 = 32'ye indirir
agacOzeti(5, 24)    # Doğru: num_leaves < 2^max_depth; iki sınır da anlamlı
# Çıktı:
# max_depth=-1, num_leaves=500 -> en çok 500 yaprak, derinlik 23
# max_depth= 5, num_leaves=500 -> en çok 32 yaprak, derinlik 5
# max_depth= 5, num_leaves= 24 -> en çok 24 yaprak, derinlik 5