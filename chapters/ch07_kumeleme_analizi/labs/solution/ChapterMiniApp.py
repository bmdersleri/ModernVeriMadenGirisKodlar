# File: ChapterMiniApp.python
# Amac: bolum boyunca ogrenilen tum kumeleme tekniklerini tek bir
# uygulamada birlestirmek
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster


class KumelemeAnaliziUygulamasi:
    """Musteri verisi uzerinde uc farkli kumeleme yaklasimini karsilastirir."""

    def __init__(self, veriCercevesi, sayisalKolonlar):
        self.veri = veriCercevesi
        self.sayisalKolonlar = sayisalKolonlar
        self.olceklenmisVeri = None

    def on_isle(self):
        # Sayisal kolonlari standartlastir, kumeleme icin hazirla
        olcekleyici = StandardScaler()
        self.olceklenmisVeri = olcekleyici.fit_transform(
            self.veri[self.sayisalKolonlar]
        )
        return self.olceklenmisVeri

    def en_iyi_k_bul(self, kAraligi=range(2, 7)):
        # Silhouette skoruyla optimum k degerini belirle
        sonuclar = {}
        for kDegeri in kAraligi:
            model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
            etiketler = model.fit_predict(self.olceklenmisVeri)
            sonuclar[kDegeri] = silhouette_score(self.olceklenmisVeri, etiketler)
        return max(sonuclar, key=sonuclar.get), sonuclar

    def kmeans_uygula(self, kDegeri):
        model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
        return model.fit_predict(self.olceklenmisVeri)

    def hiyerarsik_uygula(self, kDegeri):
        model = AgglomerativeClustering(n_clusters=kDegeri, linkage="ward")
        return model.fit_predict(self.olceklenmisVeri)

    def dbscan_uygula(self, epsDegeri=0.5, minOrneklem=5):
        model = DBSCAN(eps=epsDegeri, min_samples=minOrneklem)
        etiketler = model.fit_predict(self.olceklenmisVeri)
        gurultuSayisi = list(etiketler).count(-1)
        return etiketler, gurultuSayisi

    def rapor_uret(self):
        # Uc yontemi de calistirip karsilastirmali bir ozet dondur
        enIyiK, silhouetteSonuclari = self.en_iyi_k_bul()
        kmeansEtiket = self.kmeans_uygula(enIyiK)
        hiyerarsikEtiket = self.hiyerarsik_uygula(enIyiK)
        dbscanEtiket, gurultuSayisi = self.dbscan_uygula()

        return {
            "onerilen_k": enIyiK,
            "silhouette_skorlari": silhouetteSonuclari,
            "kmeans_kume_dagilimi": {
                k: list(kmeansEtiket).count(k) for k in set(kmeansEtiket)
            },
            "hiyerarsik_kume_dagilimi": {
                k: list(hiyerarsikEtiket).count(k) for k in set(hiyerarsikEtiket)
            },
            "dbscan_gurultu_sayisi": gurultuSayisi,
        }


def ana_program():
    # Ornek musteri verisi olustur (gercek projede pd.read_csv kullanilir)
    ornekVeri = pd.DataFrame({
        "aylik_harcama": [20, 25, 22, 80, 85, 78, 150, 155, 148, 30],
        "hizmet_sayisi": [1, 2, 1, 5, 6, 5, 9, 10, 9, 2],
    })

    uygulama = KumelemeAnaliziUygulamasi(ornekVeri, ["aylik_harcama", "hizmet_sayisi"])
    uygulama.on_isle()
    rapor = uygulama.rapor_uret()

    print("=== Kumeleme Analizi Raporu ===")
    print(f"Onerilen k: {rapor['onerilen_k']}")
    print(f"K-Means dagilim: {rapor['kmeans_kume_dagilimi']}")
    print(f"Hiyerarsik dagilim: {rapor['hiyerarsik_kume_dagilimi']}")
    print(f"DBSCAN gurultu sayisi: {rapor['dbscan_gurultu_sayisi']}")
    # Cikti: === Kumeleme Analizi Raporu ===
    # Cikti: Onerilen k: 3
    # Cikti: K-Means dagilim: {np.int32(0): 3, np.int32(1): 3, np.int32(2): 4}
    # Cikti: Hiyerarsik dagilim: {np.int64(0): 4, np.int64(1): 3, np.int64(2): 3}
    # Cikti: DBSCAN gurultu sayisi: 10


if __name__ == "__main__":
    ana_program()