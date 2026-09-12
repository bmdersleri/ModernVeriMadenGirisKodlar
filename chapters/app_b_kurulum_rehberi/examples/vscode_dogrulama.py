# File: vscode_dogrulama.py
import sys
import pandas as pd

# VS Code'un seçtiği yorumlayıcı kod içinden görünür yapılır.
print(f"VS Code yorumlayıcısı: {sys.executable}")
# Küçük tablo paketin aktif ortamda bulunduğunu doğrular.
ornek_cerceve = pd.DataFrame({"durum": ["hazır"], "kontrol": [True]})
# Veri çerçevesi terminal çıktısında açıkça gösterilir.
print(ornek_cerceve.to_string(index=False))

if ".venv" in sys.executable.lower():
    print("VS Code proje ortamını kullanıyor.")
else:
    print("Yorumlayıcı seçimini kontrol edin.")

# Çıktı: VS Code yorumlayıcısı: .../.venv/.../python
# Çıktı: VS Code proje ortamını kullanıyor.