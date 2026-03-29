# ================================================================
# Project: EV Adoption Behavior in India
# Description: Data cleaning and preprocessing for analysis
# Author: [Mathuvanthi Villenthi]
# Tools: Python, Pandas
# ================================================================

import pandas as pd

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
df = pd.read_excel("ev_adoption_dataset (1).xlsx")

# -----------------------------
# 2️⃣ Initial Data Exploration
# -----------------------------
# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Display general info (column types, non-null counts)
print("\nDataset info:")
print(df.info())

# Check unique values for key categorical columns
print("\nUnique values before cleaning:")
print("EV_Awareness:", df['EV_Awareness'].unique())
print("Income:", df['Income'].unique())

# -----------------------------
# 3️⃣ Standardize Text Data
# -----------------------------
# Convert all categorical text columns to lowercase to remove inconsistencies
categorical_cols = ['Age', 'Income', 'Education', 'Gender', 'Region', 'EV_Awareness', 'Cost_Concern']

for col in categorical_cols:
    df[col] = df[col].str.lower()

# Check unique values after standardization
print("\nUnique values after converting to lowercase:")
for col in categorical_cols:
    print(col, df[col].unique())

# -----------------------------
# 4️⃣ Handle Missing Values
# -----------------------------
# Check number of missing values before imputation
print("\nMissing values before filling:")
print(df.isnull().sum())

# Fill missing categorical values with 'unknown'
for col in categorical_cols:
    df[col] = df[col].fillna('unknown')

# Verify that there are no missing values left
print("\nMissing values after filling:")
print(df.isnull().sum())

# -----------------------------
# ✅ End of Data Cleaning Step
# Next steps: Encoding categorical variables for model building
# -----------------------------
# ================================================================
# Encoding Step
# ================================================================

# -----------------------------
# 1️⃣ Binary Encoding
# -----------------------------
df['EV_Awareness'] = df['EV_Awareness'].map({
    'yes': 1,
    'no': 0,
    'unknown': -1
})

print("EV_Awareness:", df['EV_Awareness'].unique())


# -----------------------------
# 2️⃣ Ordinal Encoding
# -----------------------------
ordinal_mappings = {
    'Income': {'low': 0, 'medium': 1, 'high': 2, 'unknown': -1},
    'Cost_Concern': {'low': 0, 'medium': 1, 'high': 2, 'unknown': -1},
    'Age': {'18-25': 0, '26-35': 1, '36-50': 2, 'unknown': -1},
    'Education': {'ug': 0, 'pg': 1, 'unknown': -1}
}

for col, mapping in ordinal_mappings.items():
    df[col] = df[col].map(mapping)

print("\nOrdinal columns preview:")
print(df[['Income', 'Cost_Concern', 'Age', 'Education']].head())


# -----------------------------
# 3️⃣ One-Hot Encoding (Nominal)
# -----------------------------
df = pd.get_dummies(df, columns=['Gender', 'Region'], prefix=['Gender', 'Region'])

print("\nAfter One-Hot Encoding:")
print(df.head())


# -----------------------------
# 4️⃣ Final Cleanup
# -----------------------------
# Fill any remaining NaN values
df.fillna(-1, inplace=True)

# Convert boolean (True/False) to 0/1
df = df.astype(int)


# -----------------------------
# 5️⃣ Final Check
# -----------------------------
print("\nMissing values check:")
print(df.isnull().sum())

print("\nFinal dataset info:")
print(df.info())
X = df.drop('EV_Adoption', axis=1)
y = df['EV_Adoption'] 
print(X.head())
print(y.head()) 
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
) 
print(X_train.shape)
print(X_test.shape) 
from sklearn.linear_model import LogisticRegression
model = LogisticRegression() 
model.fit(X_train, y_train)
y_pred = model.predict(X_test) 
print(y_pred[:10]) 
print("Predicted:", y_pred[:10])
print("Actual:   ", y_test.values[:10]) 
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy) 
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print(cm) 
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred)) 
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.show()
import pandas as pd
import matplotlib.pyplot as plt

# Get feature importance (coefficients)
coefficients = model.coef_[0]

# Create a DataFrame
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': coefficients
})

# Sort by importance
feature_importance = feature_importance.sort_values(by='Importance')

# Plot
plt.figure()
plt.barh(feature_importance['Feature'], feature_importance['Importance'])
plt.xlabel("Coefficient Value")
plt.title("Feature Importance in EV Adoption")
plt.show() 
df['EV_Adoption'].value_counts().plot(kind='bar')
plt.title("EV Adoption Distribution")
plt.xlabel("Adoption (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()