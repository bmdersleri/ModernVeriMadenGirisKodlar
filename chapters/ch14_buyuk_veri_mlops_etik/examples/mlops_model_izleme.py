# File: mlops_model_izleme.py
import json
from datetime import datetime, timezone
from pathlib import Path

# Model sürümü her tahmin kaydına eklenir.
# Günlük kaydı JSON Lines biçiminde tutulur.
# Zaman damgası UTC olarak yazılır.

def tahmin_kaydi_ekle(musteri_no: str, olasilik: float, model_surumu: str) -> None:
    kayit = {
        "musteri_no": musteri_no,
        "kayip_olasiligi": round(olasilik, 3),
        "model_surumu": model_surumu,
        "zaman": datetime.now(timezone.utc).isoformat(),
    }
    gunluk_yolu = Path("tahmin_gunlugu.jsonl")
    with gunluk_yolu.open("a", encoding="utf-8") as dosya:
        dosya.write(json.dumps(kayit, ensure_ascii=False) + "\n")

    print(f"Kayıt eklendi: {kayit['model_surumu']}")
    # Çıktı: Kayıt eklendi: churn-xgb-1.2.0
    # Çıktı: Tahmin günlüğü güncellendi.

tahmin_kaydi_ekle("M-1042", 0.782, "churn-xgb-1.2.0")