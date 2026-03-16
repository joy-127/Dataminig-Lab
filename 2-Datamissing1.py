import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Load dataset ---
df = pd.read_csv(r"C:\Users\Admin\Desktop\DataMining Lab\Datamining Lab Dataset\Two.csv")

# --- Missing values before imputation ---
missing_before = df.isnull().sum()

# --- Fill missing values ---
num = df.select_dtypes(include='number').columns
df[num] = df[num].fillna(df[num].mean())

cat = df.select_dtypes(include='object').columns
for c in cat:
    df[c] = df[c].fillna(df[c].mode()[0])

# --- Missing values after imputation ---
missing_after = df.isnull().sum()
print("Missing values after imputation:\n", missing_after)

# --- 1. Bar plot: missing values before & after ---
plt.figure(figsize=(8,4))
width = 0.35

plt.bar(missing_before.index, missing_before.values,
        width=width, label='Before', color='red')

plt.bar(missing_after.index, missing_after.values,
        width=width, label='After', color='green', alpha=0.7)

plt.ylabel("Number of Missing Values")
plt.title("Missing Values Before & After Imputation")
plt.xticks(rotation=45)
plt.legend()
plt.show()

