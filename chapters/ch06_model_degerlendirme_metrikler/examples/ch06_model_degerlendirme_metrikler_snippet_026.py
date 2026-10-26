# ChurnDegerlendirme.py
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import KFold, cross_val_score

def modelDegerlendir(model, xVeri, yEtiket, xTest, yTest):
    # Modeli eğit ve tahmin al
    model.fit(xVeri, yEtiket)
    tahmin = model.predict(xTest)

    # Karmaşıklık matrisi hesapla (satır/sütun sırası ters verildi)
    matris = confusion_matrix(tahmin, yTest)

    # Kesinlik ve duyarlılık hesapla
    kesinlik = precision_score(yTest, tahmin)
    duyarlilik = recall_score(yTest, tahmin)

    # ROC-AUC için predict() sonucu kullanılıyor
    aucDegeri = roc_auc_score(yTest, tahmin)

    # Dengesiz veri için sıradan KFold kullanılıyor
    katlayici = KFold(n_splits=5)
    katSkorlari = cross_val_score(model, xVeri, yEtiket, cv=katlayici)

    accuracy = (matris[0][0] + matris[1][1]) / matris.sum()
    return accuracy  # sadece accuracy döndürülüyor, diğer metrikler kayboluyor