import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/six.csv")

# Step 2: Clean column names (removes unwanted spaces)
df.columns = df.columns.str.strip()

# Step 3: Show column names (to verify dataset structure)
print("Columns in dataset:")
print(df.columns)

# Step 4: Encode categorical features
cat_cols = ['job', 'marital', 'education', 'housing', 'loan']

for col in cat_cols:
    if col in df.columns:   # check if column exists
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

# Step 5: Encode target variable
if 'y' in df.columns:
    df['y'] = LabelEncoder().fit_transform(df['y'])

# Step 6: Separate features and target
X = df.drop(columns=['y'])
y = df['y']

# Step 7: Feature scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Step 8: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 9: Train Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Step 10: Predict
y_pred = rf.predict(X_test)

# Step 11: Evaluate model
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred)

print("\nAccuracy:", acc)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", cr)