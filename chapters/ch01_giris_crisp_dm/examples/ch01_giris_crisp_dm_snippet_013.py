# Kullanılan Python ve pandas sürümü kayda alınır.
# Bu bilgiler tekrarlanabilirlik için rapora eklenir.
# Aynı defter temiz çekirdekten yeniden çalıştırılmalıdır.

import sys
import pandas as pd

print("Python sürümü:", sys.version.split()[0])
print("pandas sürümü:", pd.__version__)

# Çıktı (örnek çalıştırma; sürümler kuruluma göre değişir):
# Python sürümü: 3.13.15
# pandas sürümü: 3.1.0