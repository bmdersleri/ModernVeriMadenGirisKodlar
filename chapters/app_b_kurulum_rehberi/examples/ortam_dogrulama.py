# File: ortam_dogrulama.py
import platform
import sys

# Aktif Python yorumlayıcısının sürümü okunur.
python_surumu = sys.version_info
# Kodun gerçekten hangi yorumlayıcıyla çalıştığı gösterilir.
yorumlayici_yolu = sys.executable
# İşletim sistemi adı tanılama amacıyla saklanır.
isletim_sistemi = platform.platform()

print(
    f"Python sürümü: {python_surumu.major}.{python_surumu.minor}.{python_surumu.micro}"
)
print(f"Yorumlayıcı yolu: {yorumlayici_yolu}")
print(f"İşletim sistemi: {isletim_sistemi}")

if python_surumu >= (3, 12):
    print("Ortam durumu: Python sürümü uygundur.")
else:
    print("Ortam durumu: Python 3.12 veya daha yeni bir sürüm kurun.")

# Çıktı: Python sürümü: 3.12.x
# Çıktı: Ortam durumu: Python sürümü uygundur.