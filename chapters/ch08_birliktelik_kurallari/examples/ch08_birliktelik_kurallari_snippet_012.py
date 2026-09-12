# Doğru: eşik kademeli olarak düşürülüp aday sayısı gözlemlenerek ayarlanır
for esik in (0.05, 0.02, 0.01):
    adaySayisi = len(apriori(buyukIslemMatrisi, min_support=esik, use_colnames=True))
    print(f"min_support={esik}: {adaySayisi} öğe kümesi")
    if adaySayisi > 5000:
        print("Eşik çok düşük, hesaplama maliyeti yüksek olabilir.")
        break