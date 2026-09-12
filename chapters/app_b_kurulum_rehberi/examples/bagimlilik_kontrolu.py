# File: bagimlilik_kontrolu.py
from importlib.metadata import PackageNotFoundError, version
import sys

# Kontrol edilecek paketler proje gereksinimlerini temsil eder.
paket_adlari = ["pandas", "numpy", "scikit-learn", "jupyterlab"]
# Her paket için sürüm bilgisi güvenli biçimde okunur.
bulunan_paketler = []
# Aktif yorumlayıcı proje ortamı açısından raporlanır.
print(f"Aktif yorumlayıcı: {sys.executable}")

for paket_adi in paket_adlari:
    try:
        paket_surumu = version(paket_adi)
        bulunan_paketler.append(paket_adi)
        print(f"{paket_adi}: {paket_surumu}")
    except PackageNotFoundError:
        print(f"EKSİK PAKET: {paket_adi}")

if len(bulunan_paketler) == len(paket_adlari):
    print("Bağımlılık denetimi başarılı.")
else:
    print("Eksik paketleri 'uv add' ile kurun.")

# Çıktı: pandas: 2.x.x
# Çıktı: Bağımlılık denetimi başarılı.