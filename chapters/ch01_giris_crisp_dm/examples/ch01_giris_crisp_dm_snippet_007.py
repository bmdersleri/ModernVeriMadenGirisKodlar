# İş hedefi ölçülebilir bir ifadeye dönüştürülür.
# Başarı ölçütü israf oranına bağlanır.
# Veri sorusu daha sonra bu hedeften türetilir.

isHedefi = {
    "amac": "Sandviç israfını azaltmak",
    "basari_olcutu": "Aylık israf oranını yüzde 15 azaltmak",
    "hizmet_kosulu": "Kaçan talep, toplam talebin en çok yüzde 3'ü",
    "veri_sorusu": "Hangi günlerde talep daha yüksektir?"
}

for anahtar, deger in isHedefi.items():
    print(f"{anahtar}: {deger}")

# Çıktı:
# amac: Sandviç israfını azaltmak
# basari_olcutu: Aylık israf oranını yüzde 15 azaltmak
# hizmet_kosulu: Kaçan talep, toplam talebin en çok yüzde 3'ü
# veri_sorusu: Hangi günlerde talep daha yüksektir?