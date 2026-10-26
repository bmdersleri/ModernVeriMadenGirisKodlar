# File: jupyter_ortam_kontrolu.py
# %% Hücre 1: çekirdeğin kullandığı Python yorumlayıcısı denetlenir.
import sys
import pandas as pd
import numpy as np

print(f"Çekirdek yorumlayıcısı: {sys.executable}")

# %% Hücre 2: paket sürümleri etkileşimli ortamda ayrıca doğrulanır.
print(f"pandas sürümü: {pd.__version__}")
print(f"numpy sürümü: {np.__version__}")

# %% Hücre 3: küçük tablo, çekirdeğin veri bilimi paketlerine eriştiğini gösterir.
deneme_cercevesi = pd.DataFrame(
    {"musteri": ["Elif", "Yasemin", "Bahar"], "aylik_ucret": [70, 90, 65]}
)
print(deneme_cercevesi)