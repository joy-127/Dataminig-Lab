import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

# --- Load dataset ---
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:, :-1]

# --- DBSCAN clustering ---
db = DBSCAN(eps=0.5, min_samples=5)
labels = db.fit_predict(X)
print("Unique cluster labels:", set(labels))

# --- 2D Scatter Plot ---
plt.figure(figsize=(6,5))
# Noise points are labeled -1
unique_labels = set(labels)
colors = [plt.cm.tab10(i) for i in range(len(unique_labels))]

for k, col in zip(unique_labels, colors):
    class_member_mask = (labels == k)
    xy = X[class_member_mask]
    if k == -1:
        # Noise points in black
        plt.scatter(xy.iloc[:,0], xy.iloc[:,1], c='k', marker='x', label='Noise')
    else:
        plt.scatter(xy.iloc[:,0], xy.iloc[:,1], c=[col], label=f'Cluster {k}', s=50)

plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.title("DBSCAN Clustering (2D view)")
plt.legend()
plt.show()
