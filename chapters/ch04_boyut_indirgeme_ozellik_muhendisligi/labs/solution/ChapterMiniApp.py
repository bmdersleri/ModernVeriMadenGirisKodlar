# ChapterMiniApp.python
# Özellik mühendisliği, PCA, özellik seçimi ve t-SNE'yi tek pipeline'da birleştirir
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.manifold import TSNE


class OznitelikMuhendisligiPipeline:
    # Ham Telco Churn verisinden model-hazır ve görselleştirme-hazır çıktı üretir

    def __init__(self, varyansEsigi=0.90, secilecekOznitelikSayisi=6):
        self.olcekleyici = StandardScaler()
        self.pcaModeli = PCA(n_components=varyansEsigi, random_state=42)
        self.oznitelikSecici = SelectKBest(
            score_func=f_classif, k=secilecekOznitelikSayisi
        )

    def ozellik_turet(self, veri, referansTarih):
        # Ham sütunlardan kıdem ve oran özniteliği türetir
        veri = veri.copy()
        veri["musteriKidemAy"] = (
            (referansTarih - veri["sozlesmeBaslangic"]).dt.days // 30
        )
        veri["ucretOraniAylikToplam"] = np.where(
            veri["toplamUcret"] > 0,
            veri["aylikUcret"] / veri["toplamUcret"],
            0.0,
        )
        return veri.drop(columns=["sozlesmeBaslangic"])

    def egit(self, egitimVerisi, egitimHedef, referansTarih):
        # Tüm dönüşümler yalnızca eğitim verisiyle öğrenilir
        egitimTuretilmis = self.ozellik_turet(egitimVerisi, referansTarih)
        sayisalSutunlar = egitimTuretilmis.drop(columns=["musteriId"])

        egitimOlcekli = self.olcekleyici.fit_transform(sayisalSutunlar)
        egitimSecili = self.oznitelikSecici.fit_transform(egitimOlcekli, egitimHedef)
        egitimPca = self.pcaModeli.fit_transform(egitimSecili)
        return egitimPca

    def uygula(self, testVerisi, referansTarih):
        # Test verisine yalnızca öğrenilmiş dönüşümler uygulanır (transform)
        testTuretilmis = self.ozellik_turet(testVerisi, referansTarih)
        sayisalSutunlar = testTuretilmis.drop(columns=["musteriId"])

        testOlcekli = self.olcekleyici.transform(sayisalSutunlar)
        testSecili = self.oznitelikSecici.transform(testOlcekli)
        testPca = self.pcaModeli.transform(testSecili)
        return testPca

    def gorsellestirme_icin_izdusum(self, tumVeri, referansTarih):
        # t-SNE yalnızca görselleştirme amaçlıdır, eğitim/test ayrımı yapılmaz
        turetilmis = self.ozellik_turet(tumVeri, referansTarih)
        sayisalSutunlar = turetilmis.drop(columns=["musteriId"])
        olcekli = StandardScaler().fit_transform(sayisalSutunlar)
        return TSNE(
            n_components=2, perplexity=10, random_state=42
        ).fit_transform(olcekli)


def main():
    # Sentetik eğitim ve test müşteri verisi oluşturuluyor
    rastgeleUretici = np.random.default_rng(21)
    referansTarih = pd.Timestamp("2024-06-01")

    def veri_uret(n):
        return pd.DataFrame({
            "musteriId": [f"M{i:03d}" for i in range(n)],
            "sozlesmeBaslangic": pd.to_datetime("2022-01-01") +
                pd.to_timedelta(rastgeleUretici.integers(0, 900, n), unit="D"),
            "aylikUcret": rastgeleUretici.normal(70, 20, n),
            "toplamUcret": rastgeleUretici.normal(2000, 800, n),
            "hizmetSayisi": rastgeleUretici.integers(1, 9, n),
            "destekTaleplerinSayisi": rastgeleUretici.integers(0, 10, n),
            "odemeGecikmesi": rastgeleUretici.integers(0, 5, n),
        })

    egitimVerisi = veri_uret(300)
    testVerisi = veri_uret(100)
    egitimHedef = (egitimVerisi["destekTaleplerinSayisi"] > 6).astype(int)

    pipeline = OznitelikMuhendisligiPipeline()
    egitimSonucu = pipeline.egit(egitimVerisi, egitimHedef, referansTarih)
    testSonucu = pipeline.uygula(testVerisi, referansTarih)

    print("Eğitim PCA çıktı şekli:", egitimSonucu.shape)
    print("Test PCA çıktı şekli:", testSonucu.shape)
    # Çıktı:
    # Eğitim PCA çıktı şekli: (300, 6)
    # Test PCA çıktı şekli: (100, 6)


if __name__ == "__main__":
    main()