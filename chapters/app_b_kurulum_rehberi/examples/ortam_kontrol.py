# File: ortam_kontrol.py
import sys
import pandas as pd

# Aktif yorumlayıcı yolu tanılama için doğru öznitelikten alınır.
aktif_ortam = sys.executable
# Her sütunda aynı sayıda gözlem bulunur.
musteri_verisi = {"musteri_no": [1, 2], "ayrildi_mi": [0, 1]}
# pandas takma adıyla geçerli bir veri çerçevesi oluşturulur.
musteri_cercevesi = pd.DataFrame(musteri_verisi)

hedef_degerler_gecerli_mi = musteri_cercevesi["ayrildi_mi"].isin([0, 1]).all()

if hedef_degerler_gecerli_mi:
    print("Hedef değerler uygundur.")
else:
    print("Hedef değerleri kontrol edin.")

print(f"Yorumlayıcı: {aktif_ortam}")

# Çıktı: Hedef değerler uygundur.
# Çıktı: Yorumlayıcı: C:\Users\ogrenci\vm-proje\.venv\Scripts\python.exe