# CODE_META: id=ch02-mini-uygulama, validation_mode=runnable
# File: ChapterMiniApp.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class OgrenciEDA:
    """Öğrenci başarı verisi için temel EDA işlemlerini yürütür."""

    def __init__(self, ogrenci_verisi):
        # Veri çerçevesi sınıf içinde saklanır.
        # Tüm analizler aynı veri üzerinde kademeli ilerler.
        # Eksik değerler analizden önce denetlenir.
        self.ogrenci_verisi = ogrenci_verisi.copy()

    def veri_dogrula(self):
        gerekli_sutunlar = [
            "calisma_saati", "devamsizlik_gunu", "sinav_notu", "bolum"
        ]
        eksik_sutunlar = set(gerekli_sutunlar) - set(self.ogrenci_verisi.columns)

        if eksik_sutunlar:
            raise ValueError(f"Eksik sütunlar: {eksik_sutunlar}")

        # Eksikler doldurulmadan önce raporlanır; sonra sayım 0 olurdu.
        print("Eksik değerler (doldurmadan önce):")
        print(self.ogrenci_verisi.isnull().sum())

        medyan = self.ogrenci_verisi["calisma_saati"].median()
        self.ogrenci_verisi["calisma_saati"] = self.ogrenci_verisi[
            "calisma_saati"
        ].fillna(medyan)
        print(f"calisma_saati eksikleri medyan ({medyan:.1f}) ile dolduruldu.")

    def ozet_yazdir(self):
        # Betimsel istatistikler yazdırılır.
        # Çarpıklık dağılım biçimini özetler.
        # Korelasyon matrisi sonraki grafik için hazırlanır.
        print("\nBetimsel istatistikler:")
        print(self.ogrenci_verisi.describe())

        carpiklik = self.ogrenci_verisi["sinav_notu"].skew()
        print(f"\nNot çarpıklığı: {carpiklik:.2f}")

        korelasyon_matrisi = self.ogrenci_verisi.corr(numeric_only=True)
        print("\nKorelasyon matrisi:")
        print(korelasyon_matrisi)
        return korelasyon_matrisi

    def grafikleri_uret(self, korelasyon_matrisi):
        # Birinci grafik not dağılımını gösterir.
        # İkinci grafik bölüm gruplarını karşılaştırır.
        # Üçüncü grafik tüm sayısal ilişkileri özetler.
        figür, eksenler = plt.subplots(1, 3, figsize=(16, 4))

        sns.histplot(
            data=self.ogrenci_verisi, x="sinav_notu", kde=True, ax=eksenler[0]
        )
        eksenler[0].set_title("Not dağılımı")

        sns.boxplot(
            data=self.ogrenci_verisi, x="bolum", y="sinav_notu", ax=eksenler[1]
        )
        eksenler[1].set_title("Bölümlere göre not")

        sns.heatmap(
            korelasyon_matrisi, annot=True, cmap="coolwarm",
            vmin=-1, vmax=1, ax=eksenler[2]
        )
        eksenler[2].set_title("Korelasyon ısı haritası")

        plt.tight_layout()
        plt.show()


def main():
    # Uygulama için örnek öğrenci verisi oluşturulur.
    # Aynı bağlamdaki tüm EDA teknikleri birlikte uygulanır.
    # Sonuçlar veri hazırlama kararlarına temel oluşturur.
    ogrenci_verisi = pd.DataFrame({
        "bolum": [
            "Bilgisayar", "Bilgisayar", "Elektrik", "Elektrik", "Bilgisayar", "Elektrik"
        ],
        "calisma_saati": [8, 12, None, 18, 22, 15],
        "devamsizlik_gunu": [10, 6, 8, 3, 1, 5],
        "sinav_notu": [56, 70, 65, 84, 94, 76]
    })

    analiz = OgrenciEDA(ogrenci_verisi)
    analiz.veri_dogrula()
    korelasyon_matrisi = analiz.ozet_yazdir()
    analiz.grafikleri_uret(korelasyon_matrisi)

    # Çıktı: Eksik değer özeti, istatistikler ve üç EDA grafiği üretilir.


if __name__ == "__main__":
    main()