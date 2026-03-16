from sklearn.cluster import DBSCAN
import pandas as pd
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:,:-1]
db = DBSCAN(eps=0.5, min_samples=5)
labels = db.fit_predict(X)
print(set(labels))
