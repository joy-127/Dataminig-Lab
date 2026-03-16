from sklearn.cluster import AgglomerativeClustering
import pandas as pd
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:,:-1]
hc = AgglomerativeClustering(n_clusters=3)
labels = hc.fit_predict(X)
print(labels[:20])
