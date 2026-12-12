# Modern Veri Madenciliğine Giriş — Companion Code Repository

**Yazar:** Prof. Dr. İsmail KIRBAŞ  
**Proje:** `modern-veri-madenciligine-giris`  

Bu depo, **Modern Veri Madenciliğine Giriş** kitabındaki tüm kod örneklerini, hata ayıklama alıştırmalarını ve çalıştırılabilir laboratuvar projelerini içerir.

## Depo Yapısı

- `datasets/`: Kitabın kayıtlı sentetik veri kümeleri (`registry.yaml`).
- `chapters/`: Bölüm bazlı organize edilmiş laboratuvar projeleri.
  - `chapters/<bölüm>/examples/`: Bağımsız, çalışan kod örnekleri.
  - `chapters/<bölüm>/labs/starter/`: Alıştırma başlangıç kodları (öğrencinin çözmesi için).
  - `chapters/<bölüm>/labs/solution/`: Çalışan eksiksiz çözümler ve bölüm mini uygulamaları.
- `test.sh` / `test.ps1`: Yerel kod doğrulama betikleri (tamamen çevrimdışı ve ücretsiz, bulut CI kotası gerektirmez).

## Hızlı Başlangıç

### Gereksinimler
- Python 3.12 veya üstü (kitaptaki kodlar Python 3.13 ile denenmiştir)
- Paketler: `uv add pandas numpy scipy scikit-learn imbalanced-learn xgboost lightgbm optuna shap lime mlxtend matplotlib seaborn jupyterlab ipykernel` (ayrıntı: Ek B) ya da `pip install -r requirements.txt`
- Veri kümeleri `datasets/` klasöründedir; kodlar bu klasörü bulundukları klasörden yukarı doğru arar.

### Doğrulama ve Test
Depodaki tüm çalışan kodları yerel makinenizde test etmek için:

**Linux / macOS:**
```bash
chmod +x test.sh
./test.sh
```

**Windows (PowerShell):**
```powershell
.\test.ps1
```

## Bölüm Dizini

Klasör adları bölüm numarasını değil, ilk sürümdeki sırayı izler.

- [`on_soz_nasil_kullanmali`](chapters/on_soz_nasil_kullanmali/README.md) — Bu Kitabı Nasıl Kullanmalı?
- [`ch01_giris_crisp_dm`](chapters/ch01_giris_crisp_dm/README.md) — Modern Veri Madenciliğine Giriş ve CRISP-DM Metodolojisi
- [`ch02_eda_gorsellestirme`](chapters/ch02_eda_gorsellestirme/README.md) — Keşifçi Veri Analizi (EDA) ve İstatistiksel Görselleştirme
- [`ch03_veri_on_isleme`](chapters/ch03_veri_on_isleme/README.md) — Veri Ön İşleme: Eksik Veriler, Aykırı Değerler ve Dönüştürme
- [`ch04_boyut_indirgeme_ozellik_muhendisligi`](chapters/ch04_boyut_indirgeme_ozellik_muhendisligi/README.md) — Özellik Mühendisliği ve Boyut İndirgeme
- [`ch05_siniflandirma_temelleri`](chapters/ch05_siniflandirma_temelleri/README.md) — Sınıflandırmaya Giriş: Karar Ağaçları, k-NN, Naive Bayes ve SVM
- [`ch06_model_degerlendirme_metrikler`](chapters/ch06_model_degerlendirme_metrikler/README.md) — Model Değerlendirme, Çapraz Doğrulama ve Metrikler
- [`ch06b_regresyon_analizi`](chapters/ch06b_regresyon_analizi/README.md) — Bölüm 7: Regresyon Analizi: Doğrusal Regresyon, Düzenlileştirme ve Regresyon Ağaçları
- [`ch07_kumeleme_analizi`](chapters/ch07_kumeleme_analizi/README.md) — Kümeleme Analizi: K-Means, Hiyerarşik Kümeleme ve DBSCAN
- [`ch08_birliktelik_kurallari`](chapters/ch08_birliktelik_kurallari/README.md) — Birliktelik Kuralı Madenciliği: Apriori ve FP-Growth
- [`ch09_topluluk_ogrenmesi`](chapters/ch09_topluluk_ogrenmesi/README.md) — Topluluk Öğrenmesi: Bagging ve Rastgele Orman
- [`ch10_gradyan_artirma`](chapters/ch10_gradyan_artirma/README.md) — İleri Gradyan Artırma: XGBoost, LightGBM ve Optimizasyon
- [`ch11_dengesiz_veri_ve_tuzaklar`](chapters/ch11_dengesiz_veri_ve_tuzaklar/README.md) — Dengesiz Veri Kümeleri ve Gerçek Dünya Veri Tuzakları
- [`ch12_metin_madenciligi_nlp`](chapters/ch12_metin_madenciligi_nlp/README.md) — Metin Madenciliğine Giriş: TF-IDF ve Duygu Analizi
- [`ch13_aciklanabilir_yapay_zeka_xai`](chapters/ch13_aciklanabilir_yapay_zeka_xai/README.md) — Açıklanabilir Yapay Zekâ ve Model Yorumlanabilirliği (XAI)
- [`ch14_buyuk_veri_mlops_etik`](chapters/ch14_buyuk_veri_mlops_etik/README.md) — Büyük Veri, MLOps Temelleri, Etik ve Veri Gizliliği
- [`app_a_capstone_proje`](chapters/app_a_capstone_proje/README.md) — Ek A: Uçtan Uca Bütünleşik Capstone Proje: Telco Churn Tahmini ve XAI Raporu
- [`app_b_kurulum_rehberi`](chapters/app_b_kurulum_rehberi/README.md) — Ek B: Python ve Veri Bilimi Çalışma Ortamı Kurulum Kılavuzu
