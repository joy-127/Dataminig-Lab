from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pandas as pd
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")

X = df[['sepal_length','sepal_width']]
print(MinMaxScaler().fit_transform(X)[:5])
print(StandardScaler().fit_transform(X)[:5])
