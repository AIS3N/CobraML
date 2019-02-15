import pandas as pd
from pandas import Series, DataFrame

filename="shot_logs.csv"
raw = pd.read_csv(filename)
raw.info()
raw.describe()
