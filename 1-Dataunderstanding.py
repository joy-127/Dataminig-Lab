import pandas as pd
df = pd.read_csv(r"C:\Users\Admin\Desktop\DataMining Lab\Datamining Lab Dataset\one.csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
