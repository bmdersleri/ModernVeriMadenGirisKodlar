import pandas as pd
import numpy as np

# Örnek Telco Churn benzeri ham veri seti oluşturuluyor
musteriVerisi = pd.DataFrame({
    "musteriId": ["M001", "M002", "M003", "M004"],
    "sozlesmeBaslangic": pd.to_datetime(
        ["2023-01-15", "2021-06-01", "2024-03-10", "2020-11-20"]
    ),
    "aylikUcret": [65.50, 89.90, 45.00, 110.25],
    "toplamUcret": [786.00, 3237.60, 135.00, 5731.00],
    "hizmetSayisi": [3, 6, 2, 8],
})

# Referans tarih: verinin toplandığı gün (analiz anı)
referansTarih = pd.Timestamp("2024-06-01")

# 1) Tarih ayrıştırma: sözleşme başlangıcından bu yana geçen ay sayısı (kıdem)
musteriVerisi["musteriKidemAy"] = (
    (referansTarih - musteriVerisi["sozlesmeBaslangic"]).dt.days // 30
)

# 2) Oran özniteliği: aylık ücretin toplam ücrete oranı (harcama yoğunluğu)
musteriVerisi["ucretOraniAylikToplam"] = (
    musteriVerisi["aylikUcret"] / musteriVerisi["toplamUcret"]
)

# 3) Etkileşim özniteliği: hizmet sayısı ile aylık ücretin çarpımı
#    (çok hizmetli + yüksek ücretli müşteriyi tek sütunda temsil eder)
musteriVerisi["hizmetUcretEtkilesimi"] = (
    musteriVerisi["hizmetSayisi"] * musteriVerisi["aylikUcret"]
)

print(musteriVerisi[[
    "musteriId", "musteriKidemAy", "ucretOraniAylikToplam", "hizmetUcretEtkilesimi"
]])
# Çıktı:
#   musteriId  musteriKidemAy  ucretOraniAylikToplam  hizmetUcretEtkilesimi
# 0      M001              16               0.083333                   196.5
# 1      M002              36               0.027767                   539.4
# 2      M003               2               0.333333                    90.0
# 3      M004              42               0.019237                   882.0