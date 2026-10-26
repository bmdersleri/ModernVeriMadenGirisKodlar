from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score

# Bu blok bolum12_kod04'ün devamıdır; eğitilmiş boru hattı oradan alınır.
# İçe aktarma kod04'ü de çalıştırır ve onun çıktısını önce basar.
from duygu_analizi_boru_hatti import (
    duygu_boru_hatti, duygu_etiketleri, test_yorumlari, yorumlar,
)
vektorlestirici = duygu_boru_hatti.named_steps["tfidf"]
siniflandirici = duygu_boru_hatti.named_steps["siniflandirici"]
terimler = vektorlestirici.get_feature_names_out()
katsayilar = siniflandirici.coef_[0]

# 1) Katsayılar: eşit katsayılı terimler alfabetik sırayla yazılır.
olumsuz = sorted(zip(katsayilar, terimler))[:3]
olumlu = sorted(zip(-katsayilar, terimler))[:3]
print("En olumsuz:", ", ".join(f"{t} ({k:+.3f})" for k, t in olumsuz))
print("En olumlu:", ", ".join(f"{t} ({-k:+.3f})" for k, t in olumlu))
print(f"Kesişim: {siniflandirici.intercept_[0]:+.3f}")

# 2) Test yorumlarının token'larından kaçı eğitim sözlüğünde?
analizci = vektorlestirici.build_analyzer()
for yorum in test_yorumlari:
    tokenlar = analizci(yorum)
    bilinen = [t for t in tokenlar if t in vektorlestirici.vocabulary_]
    print(f"{len(bilinen)}/{len(tokenlar)} sözlükte: {bilinen}")

# 3) 8 yorumun tamamında çapraz doğrulama (her katmanda yeniden fit).
katmanli = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
skorlar = cross_val_score(duygu_boru_hatti, yorumlar, duygu_etiketleri, cv=katmanli)
print("4 katlı doğruluklar:", skorlar.round(3).tolist())
print(f"Ortalama: {skorlar.mean():.3f} ± {skorlar.std():.3f}")
birini_disarida = cross_val_score(
    duygu_boru_hatti, yorumlar, duygu_etiketleri, cv=LeaveOneOut()
)
print(f"Birini dışarıda bırak doğruluğu: {birini_disarida.mean():.3f}")