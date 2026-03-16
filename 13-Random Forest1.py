import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# --- Split dataset ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# --- Train Random Forest ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred = rf.predict(X_test)

# --- Accuracy ---
acc = accuracy_score(y_test, pred)
print("Accuracy:", acc)



# --- 2. Feature Importance ---
feat_importances = rf.feature_importances_
features = X.columns
plt.figure(figsize=(6,4))
sns.barplot(x=feat_importances, y=features)
plt.title("Feature Importance")
plt.show()
