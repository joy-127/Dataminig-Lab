from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:,:-1]
km = KMeans(n_clusters=3).fit(X)
labels = km.labels_
print("Silhoutte Score:", silhouette_score(X, labels))
 

