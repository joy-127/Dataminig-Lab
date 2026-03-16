import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# --- Transactions ---
transactions = [
    ["milk","bread"],
    ["bread","butter"],
    ["milk","bread","butter"],
    ["jam","bread"]
]

# --- Transaction Encoding ---
te = TransactionEncoder()
df = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)

# --- Apriori: Frequent Itemsets ---
freq = apriori(df, min_support=0.5, use_colnames=True)
print("Frequent Itemsets:\n", freq)

# --- Association Rules ---
rules = association_rules(freq, metric="confidence", min_threshold=0.7)
print("\nAssociation Rules:\n", rules)

# --- 1. Bar Chart of Frequent Itemsets ---
plt.figure(figsize=(6,4))
plt.bar(x=[str(x) for x in freq['itemsets']], height=freq['support'])
plt.xlabel("Itemsets")
plt.ylabel("Support")
plt.title("Frequent Itemsets (Support)")
plt.show()

# --- 2. Scatter Plot of Rules (Support vs Confidence) ---
plt.figure(figsize=(6,5))
plt.scatter(rules['support'], rules['confidence'], s=rules['lift']*50, c=rules['lift'], cmap='viridis')
plt.colorbar(label='Lift')
plt.xlabel("Support")
plt.ylabel("Confidence")
plt.title("Association Rules Scatter Plot (size by lift)")
for i, txt in enumerate(rules['antecedents']):
    plt.annotate(','.join(list(txt)), (rules['support'][i], rules['confidence'][i]), fontsize=8, alpha=0.7)
plt.show()
