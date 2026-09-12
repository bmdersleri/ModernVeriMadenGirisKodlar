# Doğru: eşik ayrı bir doğrulama kümesinde seçilir,
# test kümesi sadece son değerlendirme içindir
enIyiEsik = esikTablosuValidation.loc[esikTablosuValidation["f1_skor"].idxmax(), "esik"]
nihaiSkor = f1_score(yTest, (olasilikTahminleriTest >= enIyiEsik).astype(int))