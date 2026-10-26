# regresyon_metrikleri.py
# Aynı MAE, farklı RMSE: büyük tek hatanın etkisi

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

gercekFatura = [120, 85, 60, 150, 95]             # gerçek aylık fatura (TL)
tahminler = {
    "Model A": [110, 90, 75, 140, 100],           # beş küçük hata
    "Model B": [120, 85, 60, 150, 140],           # tek büyük hata (45 TL)
}
for modelAdi, tahmin in tahminler.items():
    print(
        f"{modelAdi}: MAE={mean_absolute_error(gercekFatura, tahmin):.2f}  "
        f"RMSE={root_mean_squared_error(gercekFatura, tahmin):.2f}  "
        f"R²={r2_score(gercekFatura, tahmin):.3f}"
    )
# Çıktı:
# Model A: MAE=9.00  RMSE=9.75  R²=0.900
# Model B: MAE=9.00  RMSE=20.12  R²=0.572