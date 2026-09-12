# DOĞRU: seçim yalnızca eğitim kümesiyle yapılır
enIyiSecici.fit(egitimOznitelikler, egitimHedef)
secilenSutunlar = egitimOznitelikler.columns[enIyiSecici.get_support()]
testOznitelikleriSecili = testOznitelikler[secilenSutunlar]