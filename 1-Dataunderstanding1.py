import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\Admin\Desktop\DataMining Lab\Datamining Lab Dataset\one.csv")

# Clean column names
df.columns = df.columns.str.strip().str.upper()

print("Columns in dataset:", df.columns)

# Numeric positions
x = range(len(df))

plt.figure(figsize=(10,6))

# Scatter plot using AGE
plt.scatter(x, df['AGE'], color='blue')

# Add name labels
for i, name in enumerate(df['NAME']):
    plt.text(i, df['AGE'][i], name, fontsize=9, ha='center', va='bottom')

plt.xticks(x, df['NAME'], rotation=45)

plt.title("Geometric Representation of Students")
plt.xlabel("Student Name")
plt.ylabel("Age")

plt.grid(True)
plt.tight_layout()
plt.show()