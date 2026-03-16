from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")

# Features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Stratified split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Probability prediction
probs = model.predict_proba(X_test)

# ROC AUC score
auc = roc_auc_score(y_test, probs, multi_class='ovr')

print("AUC:", auc)

# Show classes
print("Classes:", np.unique(y))