from collections import Counter

# Küme üyeliği denetimi listeye göre hızlıdır.
# Bu küme konu/şikâyet arama görevi içindir; duygu analizinde
# "çok", "ama" ve "değil" listeye alınmaz.
turkce_durak_kelimeler = {"ve", "ile", "bir", "bu", "şu", "için", "çok", "ama"}

def durak_kelimeleri_filtrele(token_listesi: list[str]) -> list[str]:
    return [kelime for kelime in token_listesi if kelime not in turkce_durak_kelimeler]

ornek_tokenlar = ["internet", "çok", "yavaş", "ve", "destek", "yetersiz"]
anlamli_tokenlar = durak_kelimeleri_filtrele(ornek_tokenlar)
frekanslar = Counter(anlamli_tokenlar)

print(anlamli_tokenlar)
print(frekanslar)
# Çıktı: ['internet', 'yavaş', 'destek', 'yetersiz']
# Çıktı: Counter({'internet': 1, 'yavaş': 1, 'destek': 1, 'yetersiz': 1})