# File: jupyter_ortam_kontrolu.py
import sys
import pandas as pd
import numpy as np

# Çekirdeğin kullandığı Python yorumlayıcısı denetlenir.
print(f"Çekirdek yorumlayıcısı: {sys.executable}")
# Paket sürümleri etkileşimli ortamda ayrıca doğrulanır.
print(f"pandas sürümü: {pd.__version__}")
print(f"numpy sürümü: {np.__version__}")

# Küçük tablo, çekirdeğin veri bilimi paketlerine eriştiğini gösterir.
deneme_cercevesi = pd.DataFrame(
    {"musteri": ["Elif", "Yasemin", "Bahar"], "aylik_ucret": [70, 90, 65]}
)
print(deneme_cercevesi)