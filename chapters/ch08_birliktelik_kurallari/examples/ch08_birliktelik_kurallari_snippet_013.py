# Parça — Doğru: eşik kademeli düşürülür, sık küme sayısı gözlenerek ayarlanır
for esik in (0.05, 0.02, 0.01):
    kumeSayisi = len(apriori(buyukIslemMatrisi, min_support=esik, use_colnames=True))
    print(f"min_support={esik}: {kumeSayisi} sık öğe kümesi")
    if kumeSayisi > 5000:
        print("Eşik çok düşük, hesaplama maliyeti yüksek olabilir.")
        break
