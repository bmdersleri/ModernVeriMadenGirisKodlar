# Doğru: önce oran ölçülür, sonra karar verilir
kayipOrani = musteriVerisi.isna().any(axis=1).mean() * 100
if kayipOrani < 2:
    temizVeri = musteriVerisi.dropna()
else:
    print(f"Silme güvenli değil: satırların %{kayipOrani:.1f} kadarı etkilenecek")

# Çıktı (musteriVerisi ile):
# Silme güvenli değil: satırların %50.0 kadarı etkilenecek