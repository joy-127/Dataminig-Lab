from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd

df = pd.read_csv(r"C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")

X = StandardScaler().fit_transform(df.iloc[:, :-1])

pca = PCA(n_components=2)
pc = pca.fit_transform(X)

print(pca.explained_variance_ratio_)