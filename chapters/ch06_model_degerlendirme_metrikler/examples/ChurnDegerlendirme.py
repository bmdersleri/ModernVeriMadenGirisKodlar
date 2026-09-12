# File: ChurnDegerlendirme.python
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

def modelDegerlendir(model, xVeri, yEtiket, xTest, yTest):
    # Modeli eğit ve tahmin al
    model.fit(xVeri, yEtiket)
    tahmin = model.predict(xTest)
    olasilikTahmin = model.predict_proba(xTest)[:, 1]

    # Karmaşıklık matrisi: (gerçek, tahmin) sırası doğru
    matris = confusion_matrix(yTest, tahmin)

    # Kesinlik ve duyarlılık
    kesinlik = precision_score(yTest, tahmin)
    duyarlilik = recall_score(yTest, tahmin)

    # ROC-AUC: sürekli olasılık skoru kullanılıyor
    aucDegeri = roc_auc_score(yTest, olasilikTahmin)

    # Dengesiz veri için StratifiedKFold ve F1 skorlaması
    katlayici = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    katSkorlari = cross_val_score(model, xVeri, yEtiket, cv=katlayici, scoring="f1")

    accuracy = (matris[0][0] + matris[1][1]) / matris.sum()
    return {
        "accuracy": accuracy,
        "kesinlik": kesinlik,
        "duyarlilik": duyarlilik,
        "roc_auc": aucDegeri,
        "kfold_f1_ortalama": katSkorlari.mean(),
        "kfold_f1_std": katSkorlari.std(),
    }