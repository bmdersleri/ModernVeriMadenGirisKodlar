# Yanlis: dengesiz sinifta accuracy tek basina yanıltici
dogruluk = accuracy_score(testY, model.predict(testX))
print(f"Dogruluk: {dogruluk:.2f}")
# %80 -- ama azinlik sinifi tamamen kacirilmis olabilir