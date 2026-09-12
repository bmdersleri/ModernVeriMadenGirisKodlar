# Dogru: once oran olculur, sonra karar verilir
kayipOrani = musteriVerisi.isna().any(axis=1).mean() * 100
if kayipOrani < 2:
    temizVeri = musteriVerisi.dropna()
else:
    print(f"Silme guvenli degil: satirlarin %{kayipOrani:.1f} kadari etkilenecek")