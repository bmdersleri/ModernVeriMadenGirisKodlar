# YANLIŞ: SelectKBest tüm veriye fit ediliyor, test kümesinin bilgisi sızıyor
enIyiSecici.fit(tumOznitelikler, tumHedef)
secilenSutunlar = tumOznitelikler.columns[enIyiSecici.get_support()]