# Dosya: ChapterMiniApp.py
# Amaç: bölüm boyunca öğrenilen kümeleme tekniklerini tek bir uygulamada birleştirmek
import json

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score


def kume_dagilimi(etiketler):
    # numpy tamsayılarını Python int'ine çevir: sözlük JSON'a yazılabilsin
    return {int(k): int((etiketler == k).sum()) for k in sorted(set(etiketler))}


class KumelemeAnaliziUygulamasi:
    """Müşteri verisi üzerinde üç farklı kümeleme yaklaşımını karşılaştırır."""

    def __init__(self, veriCercevesi, sayisalKolonlar):
        self.veri = veriCercevesi
        self.sayisalKolonlar = sayisalKolonlar
        self.olceklenmisVeri = None

    def on_isle(self):
        # Sayısal sütunları standartlaştır, kümeleme için hazırla
        olcekleyici = StandardScaler()
        self.olceklenmisVeri = olcekleyici.fit_transform(
            self.veri[self.sayisalKolonlar]
        )
        return self.olceklenmisVeri

    def en_iyi_k_bul(self, kAraligi=range(2, 7)):
        # Silhouette skoruyla k adaylarını karşılaştır
        sonuclar = {}
        for kDegeri in kAraligi:
            model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
            etiketler = model.fit_predict(self.olceklenmisVeri)
            skor = silhouette_score(self.olceklenmisVeri, etiketler)
            sonuclar[kDegeri] = round(float(skor), 4)
        return max(sonuclar, key=sonuclar.get), sonuclar

    def kmeans_uygula(self, kDegeri):
        model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
        return model.fit_predict(self.olceklenmisVeri)

    def hiyerarsik_uygula(self, kDegeri):
        model = AgglomerativeClustering(n_clusters=kDegeri, linkage="ward")
        return model.fit_predict(self.olceklenmisVeri)

    def dbscan_uygula(self, epsDegeri=0.5, minOrneklem=3):
        # min_samples noktanın kendisini de sayar; 3-4 kişilik gruplarda
        # min_samples=5 hiçbir çekirdek bırakmaz ve her nokta gürültü olur
        model = DBSCAN(eps=epsDegeri, min_samples=minOrneklem)
        return model.fit_predict(self.olceklenmisVeri)

    def rapor_uret(self):
        # Üç yöntemi de çalıştırıp karşılaştırmalı bir özet döndür
        enIyiK, silhouetteSonuclari = self.en_iyi_k_bul()
        dbscanEtiket = self.dbscan_uygula()
        return {
            "onerilen_k": enIyiK,
            "silhouette_skorlari": silhouetteSonuclari,
            "kmeans_kume_dagilimi": kume_dagilimi(self.kmeans_uygula(enIyiK)),
            "hiyerarsik_kume_dagilimi": kume_dagilimi(self.hiyerarsik_uygula(enIyiK)),
            "dbscan_kume_dagilimi": kume_dagilimi(dbscanEtiket),
            "dbscan_gurultu_sayisi": int((dbscanEtiket == -1).sum()),
        }


def ana_program():
    # Örnek müşteri verisi oluştur (gerçek projede pd.read_csv kullanılır)
    ornekVeri = pd.DataFrame({
        "aylik_harcama": [20, 25, 22, 80, 85, 78, 150, 155, 148, 30],
        "hizmet_sayisi": [1, 2, 1, 5, 6, 5, 9, 10, 9, 2],
    })

    uygulama = KumelemeAnaliziUygulamasi(ornekVeri, ["aylik_harcama", "hizmet_sayisi"])
    uygulama.on_isle()
    rapor = uygulama.rapor_uret()

    print("=== Kümeleme Analizi Raporu ===")
    print(f"Önerilen k: {rapor['onerilen_k']}")
    print(f"Silhouette skorları: {rapor['silhouette_skorlari']}")
    print(f"K-Means dağılım: {rapor['kmeans_kume_dagilimi']}")
    print(f"Hiyerarşik dağılım: {rapor['hiyerarsik_kume_dagilimi']}")
    print(f"DBSCAN dağılım: {rapor['dbscan_kume_dagilimi']}")
    print(f"DBSCAN gürültü sayısı: {rapor['dbscan_gurultu_sayisi']}")
    gurultu5 = int((uygulama.dbscan_uygula(minOrneklem=5) == -1).sum())
    print(f"min_samples=5 ile DBSCAN gürültü sayısı: {gurultu5}")
    print("JSON:", json.dumps(rapor["kmeans_kume_dagilimi"]))


if __name__ == "__main__":
    ana_program()
