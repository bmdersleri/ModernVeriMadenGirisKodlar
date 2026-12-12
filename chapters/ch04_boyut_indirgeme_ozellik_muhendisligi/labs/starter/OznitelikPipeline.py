# File: OznitelikPipeline.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.manifold import TSNE

def ozellik_pipeline_calistir(egitimVerisi, testVerisi, egitimHedef):
    # Ölçekleme: tüm veri (eğitim + test) birlikte fit ediliyor
    olcekleyici = StandardScaler()
    tumVeri = pd.concat([egitimVerisi, testVerisi])
    olcekleyici.fit(tumVeri)
    egitimOlcekli = olcekleyici.transform(egitimVerisi)
    testOlcekli = olcekleyici.transform(testVerisi)

    # Özellik seçimi: k parametresi öznitelik sayısından büyük veriliyor
    secici = SelectKBest(score_func=f_classif, k=50)
    egitimSecili = secici.fit_transform(egitimOlcekli, egitimHedef)
    testSecili = secici.transform(testOlcekli)

    # PCA: bileşen sayısı yerine oran veriliyor ama tip kontrolü yok
    pcaModeli = PCA(n_components="0.90")
    egitimPca = pcaModeli.fit_transform(egitimSecili)
    testPca = pcaModeli.fit_transform(testSecili)

    # t-SNE ile test verisine yeni transform uygulanmaya çalışılıyor
    tsneModeli = TSNE(n_components=2)
    tsneModeli.fit(egitimPca)
    testGorsel = tsneModeli.transform(testPca)

    oran = egitimVerisi["aylikUcret"] / egitimVerisi["toplamUcret"]

    return egitimPca, testPca, testGorsel, oran