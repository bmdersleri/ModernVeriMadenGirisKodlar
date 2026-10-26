# destek_guven_lift.py — Blok 3: Destek, güven ve lift fonksiyonları ile
# elle doğrulama
from market_basket_islem_verisi import islemListesi


def destekHesapla(ogeKumesi, islemler):
    # Verilen öğe kümesinin tamamını içeren işlemlerin oranını döndürür.
    icerenIslemSayisi = sum(1 for islem in islemler if set(ogeKumesi).issubset(islem))
    return icerenIslemSayisi / len(islemler)


def guvenHesapla(oncul, sonuc, islemler):
    # X -> Y güveni: destek(X birleşim Y) / destek(X)
    birlesikKume = set(oncul) | set(sonuc)
    return destekHesapla(birlesikKume, islemler) / destekHesapla(oncul, islemler)


def liftHesapla(oncul, sonuc, islemler):
    # X ve Y bağımsız olsaydı beklenen değere kıyasla gerçek birliktelik oranı.
    birlesikKume = set(oncul) | set(sonuc)
    return destekHesapla(birlesikKume, islemler) / (
        destekHesapla(oncul, islemler) * destekHesapla(sonuc, islemler)
    )


# İki yönlü kural karşılaştırması: ekmek->sut ile sut->ekmek aynı desteğe,
# fakat farklı güven değerine sahip olacak.
ekmekDestegi = destekHesapla(["ekmek"], islemListesi)
sutDestegi = destekHesapla(["sut"], islemListesi)
ekmekSutBirlikteDestek = destekHesapla(["ekmek", "sut"], islemListesi)

guvenEkmekSut = guvenHesapla(["ekmek"], ["sut"], islemListesi)
guvenSutEkmek = guvenHesapla(["sut"], ["ekmek"], islemListesi)
liftDegeri = liftHesapla(["ekmek"], ["sut"], islemListesi)

print(f"Destek(ekmek): {ekmekDestegi:.3f}")
print(f"Destek(sut): {sutDestegi:.3f}")
print(f"Destek(ekmek, sut): {ekmekSutBirlikteDestek:.3f}")
print(f"Güven(ekmek -> sut): {guvenEkmekSut:.3f}")
print(f"Güven(sut -> ekmek): {guvenSutEkmek:.3f}")
print(f"Lift(ekmek -> sut): {liftDegeri:.3f}")
# Çıktı:
# Destek(ekmek): 0.611
# Destek(sut): 0.667
# Destek(ekmek, sut): 0.389
# Güven(ekmek -> sut): 0.636
# Güven(sut -> ekmek): 0.583
# Lift(ekmek -> sut): 0.955