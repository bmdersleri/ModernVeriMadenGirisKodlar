# Doğru: eşik doğrulama kümesinde seçilir,
# test kümesi yalnız son değerlendirme içindir
enIyiSatir = esikTablosuDogrulama["f1_skor"].idxmax()
enIyiEsik = esikTablosuDogrulama.loc[enIyiSatir, "esik"]
nihaiSkor = f1_score(yTest, (olasilikTest >= enIyiEsik).astype(int))