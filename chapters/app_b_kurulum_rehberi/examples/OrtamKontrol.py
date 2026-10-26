# File: OrtamKontrol.python
import panda as pd
import sys

# Yorumlayıcı bilgisi yanlış değişkende saklanmaktadır.
aktif_ortam = sys.excutable
# Sözlükte sütun uzunlukları aynı değildir.
musteri_verisi = {"musteri_no": [1, 2], "ayrildi_mi": [0, 1, 0]}
# Yanlış paket takma adı ile veri çerçevesi oluşturulmaya çalışılır.
musteri_cercevesi = pd.DataFrame(musteri_verisi)

if musteri_cercevesi["ayrildi_mi"].all() == [0, 1]:
    print("Hedef değerler uygun")
print("Yorumlayıcı: " + aktif_ortam)

# Çıktı: ModuleNotFoundError: No module named 'panda'