from dataclasses import dataclass

# Projenin iş hedefini tek yerde tutar.
# Tip ipuçları yanlış kullanımın erken fark edilmesini sağlar.
# Değerler: kampanya maliyeti 35 TL, kurtarılan müşterinin değeri 180 TL.
@dataclass
class ProjeHedefi:
    hedef_metrik: str
    kampanya_maliyeti: float
    kurtarilan_musteri_degeri: float

hedef = ProjeHedefi("PR-AUC", 35.0, 180.0)
print(f"Metrik: {hedef.hedef_metrik}")
print(f"Net değer: {hedef.kurtarilan_musteri_degeri - hedef.kampanya_maliyeti:.0f} TL")