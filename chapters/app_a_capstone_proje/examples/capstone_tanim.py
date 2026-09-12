from dataclasses import dataclass

# Projenin iş hedefini tek yerde tutar.
# Tip ipuçları yanlış kullanımın erken fark edilmesini sağlar.
# Python 3.8+ ile veri sınıfları daha düzenli proje yapısı sunar.
@dataclass
class ProjeHedefi:
    hedef_metrik: str
    kampanya_maliyeti: float
    kurtarilan_musteri_degeri: float

hedef = ProjeHedefi("PR-AUC", 35.0, 180.0)
print(f"Metrik: {hedef.hedef_metrik}")
print(f"Net değer: {hedef.kurtarilan_musteri_degeri - hedef.kampanya_maliyeti:.0f} TL")