# File: veri_bilimi_hazirlik.py
import sys
import pandas as pd

# Küçük veri kümesi Telco Churn bağlamını temsil eder.
musteri_verisi = {
    "musteri_no": [101, 102, 103],
    "aylik_ucret": [79.90, 55.50, 102.30],
    "ayrildi_mi": [0, 1, 0],
}
# Sözlük, tablo işlemleri için veri çerçevesine dönüştürülür.
musteri_cercevesi = pd.DataFrame(musteri_verisi)
# Yorumlayıcı yolu, ortamın izolasyonunu doğrulamak amacıyla raporlanır.
yorumlayici_yolu = sys.executable

print(f"Aktif yorumlayıcı: {yorumlayici_yolu}")
print("\nMüşteri tablosu:")
print(musteri_cercevesi)
print(f"\nOrtalama aylık ücret: {musteri_cercevesi['aylik_ucret'].mean():.2f}")

if musteri_cercevesi["ayrildi_mi"].isin([0, 1]).all():
    print("Hedef değişken kontrolü başarılı.")
else:
    print("Hedef değişkende beklenmeyen değer bulundu.")

if ".venv" in yorumlayici_yolu.lower():
    print("Sanal ortam işareti bulundu.")
else:
    print("Yorumlayıcı yolunu proje ayarlarından kontrol edin.")

# Çıktı: Ortalama aylık ücret: 79.23
# Çıktı: Hedef değişken kontrolü başarılı.