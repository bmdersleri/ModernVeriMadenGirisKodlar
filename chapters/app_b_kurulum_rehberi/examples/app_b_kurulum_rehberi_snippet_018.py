# Doğru: Tanımlama ve kullanım hücreleri sırayla çalıştırılır.
import pandas as pd
musteri_cercevesi = pd.DataFrame({"musteri_no": [1, 2]})
print(musteri_cercevesi.shape)
# Çıktı: (2, 1)