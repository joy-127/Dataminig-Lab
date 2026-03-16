import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# --- Load dataset ---
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:, :-1]
y = df.iloc[:, -1]  # Target for coloring

# --- Standardize features ---
X_scaled = StandardScaler().fit_transform(X)

# --- PCA ---
pca = PCA(n_components=2)
pc = pca.fit_transform(X_scaled)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

# --- 1. Explained Variance Bar Plot ---
plt.figure(figsize=(5,4))
plt.bar(x=['PC1','PC2'], height=pca.explained_variance_ratio_)
plt.ylabel("Variance Ratio")
plt.title("Explained Variance by Principal Components")
plt.show()

# --- 2. 2D Scatter Plot of PCA Components ---
plt.figure(figsize=(6,5))
for species in y.unique():
    plt.scatter(pc[y==species, 0], pc[y==species, 1], label=species)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA: 2D Projection of Iris Dataset")
plt.legend()
plt.show()
