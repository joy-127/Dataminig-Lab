import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/five.csv")
# Independent and dependent variables
X = df.drop(columns=['Price'])
y = df['Price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# Train Linear Regression model
lr = LinearRegression()
lr.fit(X_train, y_train)
pred = lr.predict(X_test)

# Metrics
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print("RMSE:", rmse)
print("R2:", r2)

# --- Plot 1: Actual vs Predicted Prices ---
plt.figure(figsize=(6,5))
plt.scatter(y_test, pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.show()

# --- Plot 2: Residuals ---
residuals = y_test - pred

plt.figure(figsize=(6,5))
plt.scatter(pred, residuals, color='green')
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel("Predicted Prices")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()