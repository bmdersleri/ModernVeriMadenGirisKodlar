# DOĞRU: yeni veri için görselleştirme gerekiyorsa tüm veri (eski+yeni) birlikte
# yeniden fit_transform edilmeli; model girdisi gerekiyorsa PCA tercih edilmeli
tumVeri = np.vstack([egitimVerisi, yeniMusteriVerisi])
tsneIzdusumTumu = TSNE(n_components=2, random_state=42).fit_transform(tumVeri)