# Yanlış dosya adı: pandas.py
import pandas as pd
# Sonuç: Python önce betiğin klasörüne bakar; yerel pandas.py gerçek paketi
# gölgeler ve pd.DataFrame gibi adlar AttributeError verir.