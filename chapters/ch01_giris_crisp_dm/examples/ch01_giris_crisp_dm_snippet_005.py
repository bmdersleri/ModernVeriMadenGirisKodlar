# Yanlış: Eksik kayıt ile sıfır satış eşit kabul edilir.
# Bu işlem ortalamayı yapay olarak düşürebilir.
# Önce eksikliğin nedeni araştırılmalıdır.

hamVeri["satis_adedi"] = hamVeri["satis_adedi"].fillna(0)