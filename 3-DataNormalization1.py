import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# --- Load dataset ---
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")

X = df[['sepal_length','sepal_width']]

# --- Scaling ---
X_minmax = MinMaxScaler().fit_transform(X)
X_standard = StandardScaler().fit_transform(X)

# --- Print first 5 rows ---
print("Original:\n", X.head())
print("\nMin-Max Scaled:\n", X_minmax[:5])
print("\nStandardized:\n", X_standard[:5])

# --- Scatter plots ---
plt.figure(figsize=(15,4))

# Original
plt.subplot(1,3,1)
plt.scatter(X['sepal_length'], X['sepal_width'], c='blue')
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Original Features")

# Min-Max Scaled
plt.subplot(1,3,2)
plt.scatter(X_minmax[:,0], X_minmax[:,1], c='green')
plt.xlabel("Sepal Length (Min-Max)")
plt.ylabel("Sepal Width (Min-Max)")
plt.title("Min-Max Scaled Features")

# Standardized
plt.subplot(1,3,3)
plt.scatter(X_standard[:,0], X_standard[:,1], c='red')
plt.xlabel("Sepal Length (Standardized)")
plt.ylabel("Sepal Width (Standardized)")
plt.title("Standardized Features")

plt.tight_layout()
plt.show()
