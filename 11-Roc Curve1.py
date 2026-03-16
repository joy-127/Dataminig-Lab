import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import label_binarize

df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# --- Binarize labels for multi-class ROC ---
classes = np.unique(y)
y_bin = label_binarize(y, classes=classes)

# --- Train-test split (stratify to keep class proportions) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)

# --- Train Logistic Regression ---
model = LogisticRegression(max_iter=1000)
model.fit(X_train, np.argmax(y_train, axis=1))

# --- Predict probabilities ---
probs = model.predict_proba(X_test)

# --- Compute multi-class AUC score ---
auc_score = roc_auc_score(y_test, probs, multi_class='ovr')
print(f"Multi-class AUC: {auc_score:.3f}")

# --- Plot ROC curve for each class ---
plt.figure(figsize=(8, 6))
for i, class_label in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test[:, i], probs[:, i])
    plt.plot(fpr, tpr, label=f"Class {class_label} (AUC = {roc_auc_score(y_test[:, i], probs[:, i]):.2f})")

plt.plot([0, 1], [0, 1], 'k--')  # Diagonal random line
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multi-class ROC Curve")
plt.legend()
plt.show()

# --- Plot Histogram of Predicted Probabilities ---
plt.figure(figsize=(8, 6))
bins = np.linspace(0, 1, 15)
for i, class_label in enumerate(classes):
    plt.hist(probs[:, i], bins=bins, alpha=0.5, label=f"Class {class_label}")

plt.xlabel("Predicted Probability")
plt.ylabel("Count")
plt.title("Histogram of Predicted Probabilities by Class")
plt.legend()
plt.show()