# Önceki örneğin devamı: musteriVerisi yukarıda tanımlandı
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(musteriVerisi.isna(), cbar=False, cmap=["#E8E8E8", "#277BC7"])
plt.title("Eksik Değer Haritası (Mavi = eksik, Gri = dolu)")
plt.xlabel("Sütun")
plt.ylabel("Satır (musteriId sırasıyla)")