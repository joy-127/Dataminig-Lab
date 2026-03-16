from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd

transactions = [
    ["milk","bread"],
    ["bread","butter"],
    ["milk","bread","butter"],
    ["jam","bread"]
]

te = TransactionEncoder()
df = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)

freq = apriori(df, min_support=0.5, use_colnames=True)

rules = association_rules(freq, metric="confidence", min_threshold=0.7)

print("Frequent Itemsets:")
print(freq)

print("\nAssociation Rules:")
print(rules)