import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Load dataset
df = pd.read_csv("dataset.csv")

# Select columns
df = df[['Age', 'Gender', 'family_history', 'work_interfere', 'treatment']]
df = df.dropna()

# Encoding
le = LabelEncoder()
for col in ['Gender', 'family_history', 'work_interfere', 'treatment']:
    df[col] = le.fit_transform(df[col])

X = df.drop("treatment", axis=1)
y = df["treatment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(),
    "Decision Tree": DecisionTreeClassifier()
}

best_model = None
best_accuracy = 0

print("\nMODEL COMPARISON RESULTS:\n")

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.2f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model

print("\nBest Model Selected:", best_model)
print("Best Accuracy:", best_accuracy)

# Save best model
joblib.dump(best_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Save confusion matrix
cm = confusion_matrix(y_test, best_model.predict(X_test_scaled))
print("\nConfusion Matrix:")
print(cm)

print("\nModel trained and saved successfully!")