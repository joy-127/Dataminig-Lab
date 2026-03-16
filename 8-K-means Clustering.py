from sklearn.cluster import KMeans
import pandas as pd

df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:,:-1]
kmeans = KMeans(n_clusters=3)
labels = kmeans.fit_predict(X)
print(kmeans.cluster_centers_)
