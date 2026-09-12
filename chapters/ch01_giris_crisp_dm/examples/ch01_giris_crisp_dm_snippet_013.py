# Kullanılan Python ve pandas sürümü kayda alınır.
# Bu bilgiler tekrarlanabilirlik için rapora eklenir.
# Aynı defter temiz çekirdekten yeniden çalıştırılmalıdır.

import sys
import pandas as pd

print("Python sürümü:", sys.version.split()[0])
print("pandas sürümü:", pd.__version__)

# Çıktı:
# Python sürümü: 3.12.x
# pandas sürümü: 2.x.x