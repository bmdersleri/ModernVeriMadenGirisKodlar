# File: ChapterMiniApp.python
# Telco Churn tahminini SHAP ve LIME ile açıklayan mini uygulamadır.
# Program hata durumlarında kullanıcıya anlaşılır mesaj verir.
# Çıktılar, müşteri temsilcisinin karar sürecine destek olur.

import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class ChurnAciklamaUygulamasi:
    def __init__(self, rastgele_durum=42):
        self.rastgele_durum = rastgele_durum
        self.model = RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )

    def veri_hazirla(self):
        # Veri kümesi sentetiktir; gerçek Telco Churn verisinin istatistiksel
        # özelliklerini yansıtacak şekilde üretilir.
        ozellik_matrisi, hedef_dizisi = make_classification(
            n_samples=400, n_features=3, n_informative=3, n_redundant=0,
            n_clusters_per_class=1, weights=[0.75, 0.25],
            random_state=self.rastgele_durum
        )
        ozellikler = pd.DataFrame(
            ozellik_matrisi, columns=["tenure", "MonthlyCharges", "TotalCharges"]
        )
        ozellikler["tenure"] = (
            ozellikler["tenure"] * 12 + 36
        ).clip(1, 72).round(0)
        ozellikler["MonthlyCharges"] = (
            ozellikler["MonthlyCharges"] * 15 + 65
        ).clip(18, 120).round(2)
        ozellikler["TotalCharges"] = (
            ozellikler["TotalCharges"] * 500 + 2000
        ).clip(0, None).round(2)
        hedef = pd.Series(hedef_dizisi, name="Churn")

        return ozellikler, hedef

    def calistir(self):
        ozellikler, hedef = self.veri_hazirla()

        egitim_ozellikleri, test_ozellikleri, egitim_hedefi, test_hedefi = (
            train_test_split(
                ozellikler,
                hedef,
                test_size=0.25,
                stratify=hedef,
                random_state=42
            )
        )

        self.model.fit(egitim_ozellikleri, egitim_hedefi)
        secili_musteri = test_ozellikleri.iloc[[0]]
        ayrilma_olasiligi = self.model.predict_proba(secili_musteri)[0, 1]

        shap_aciklayici = shap.TreeExplainer(self.model)
        shap_degerleri = shap_aciklayici.shap_values(secili_musteri)

        if isinstance(shap_degerleri, list):
            katkilar = shap_degerleri[1][0]
        else:
            katkilar = shap_degerleri[0, :, 1]

        shap_tablosu = pd.DataFrame({
            "özellik": secili_musteri.columns,
            "değer": secili_musteri.iloc[0].values,
            "SHAP katkısı": katkilar
        }).sort_values("SHAP katkısı", ascending=False)

        lime_aciklayici = LimeTabularExplainer(
            training_data=egitim_ozellikleri.values,
            feature_names=egitim_ozellikleri.columns.tolist(),
            class_names=["Ayrılmayacak", "Ayrılacak"],
            mode="classification",
            random_state=42
        )

        lime_sonucu = lime_aciklayici.explain_instance(
            secili_musteri.iloc[0].values,
            self.model.predict_proba,
            num_features=3
        )

        print("\n--- Telco Churn XAI Raporu ---")
        print(f"Ayrılma olasılığı: %{ayrilma_olasiligi * 100:.1f}")
        print("\nSHAP katkıları:")
        print(shap_tablosu.to_string(index=False))
        print("\nLIME açıklaması:")
        for kural, agirlik in lime_sonucu.as_list():
            print(f"- {kural}: {agirlik:.3f}")

        if ayrilma_olasiligi >= 0.60:
            print(
                "\nÖneri: Müşteri için kişiselleştirilmiş elde tutma "
                "teklifi hazırlanmalı."
            )
        else:
            print("\nÖneri: Müşteri rutin izleme listesinde tutulmalı.")


def main():
    try:
        uygulama = ChurnAciklamaUygulamasi()
        uygulama.calistir()
    except ValueError as hata:
        print(f"Veri işleme hatası: {hata}")


if __name__ == "__main__":
    main()

# Çıktı: Ayrılma olasılığı: %94.5
# Çıktı: SHAP ve LIME açıklamaları listelenir.
# Çıktı: Kişiselleştirilmiş elde tutma önerisi üretilir.