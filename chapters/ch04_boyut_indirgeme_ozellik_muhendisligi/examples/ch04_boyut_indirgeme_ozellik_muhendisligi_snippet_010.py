# DOĞRU: sıfır paydaya karşı koruma eklenir
musteriVerisi["oran"] = np.where(
    musteriVerisi["toplamUcret"] > 0,
    musteriVerisi["aylikUcret"] / musteriVerisi["toplamUcret"],
    0.0,
)