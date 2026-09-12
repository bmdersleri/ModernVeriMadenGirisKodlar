# Öznitelik önemlerini yatay bar grafiğiyle görselleştiriyoruz
plt.figure(figsize=(8, 5))
onemSkorlari.sort_values().plot(kind="barh", color="#277BC7")
plt.xlabel("Gini Tabanlı Önem Skoru")
plt.title("Random Forest Öznitelik Önemi (Churn Benzeri Veri Seti)")
plt.tight_layout()
plt.show()