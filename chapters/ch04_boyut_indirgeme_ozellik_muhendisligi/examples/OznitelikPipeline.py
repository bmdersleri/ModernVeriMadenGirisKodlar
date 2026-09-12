# File: OznitelikPipeline.python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

def ozellik_pipeline_calistir(egitimVerisi, testVerisi, egitimHedef):
    # Ölçekleme: yalnızca eğitim verisiyle fit edilir
    olcekleyici = StandardScaler()
    olcekleyici.fit(egitimVerisi)
    egitimOlcekli = olcekleyici.transform(egitimVerisi)
    testOlcekli = olcekleyici.transform(testVerisi)

    # Özellik seçimi: k, mevcut sütun sayısıyla sınırlandırılır
    kDegeri = min(6, egitimVerisi.shape[1])
    secici = SelectKBest(score_func=f_classif, k=kDegeri)
    egitimSecili = secici.fit_transform(egitimOlcekli, egitimHedef)
    testSecili = secici.transform(testOlcekli)

    # PCA: n_components sayısal (float) olarak verilir, yalnızca eğitimde fit edilir
    pcaModeli = PCA(n_components=0.90)
    egitimPca = pcaModeli.fit_transform(egitimSecili)
    testPca = pcaModeli.transform(testSecili)

    # Sıfıra bölme koruması eklenmiş oran özniteliği
    oran = np.where(
        egitimVerisi["toplamUcret"] > 0,
        egitimVerisi["aylikUcret"] / egitimVerisi["toplamUcret"],
        0.0,
    )

    return egitimPca, testPca, oran

# Beklenen Çıktı: egitimPca ve testPca aynı bileşen sayısına sahip iki dizi
# (örn. (n_egitim, 5) ve (n_test, 5)); oran dizisinde inf/NaN bulunmaz.