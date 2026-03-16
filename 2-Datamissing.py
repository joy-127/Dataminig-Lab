import pandas as pd

df = pd.read_csv(r"C:\Users\Admin\Desktop\DataMining Lab\Datamining Lab Dataset\Two.csv")

num = df.select_dtypes(include='number').columns
df[num] = df[num].fillna(df[num].mean())

cat = df.select_dtypes(include='object').columns
for c in cat:
    df[c] = df[c].fillna(df[c].mode()[0])

print(df.isnull().sum())