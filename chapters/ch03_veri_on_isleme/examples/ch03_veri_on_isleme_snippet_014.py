# Doğru: önce nedeni araştır, sonra kırpma (clipping) gibi daha yumuşak
# bir yöntem uygula
aylikFaturaVerisi_kirpilmis = aylikFaturaVerisi.clip(lower=altSinir, upper=ustSinir)