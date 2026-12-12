import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv("Iris.csv")

print("Dataset loaded successfully!")

# 2. Remove unnecessary columns
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# 3. Identify target column
target_col = next(
    (col for col in df.columns
     if col.strip().lower() in ["species", "class", "target"]),
    None
)

if target_col is None:
    raise ValueError("Species column not found!")

# 4. Separate input and output
X = df.drop(columns=[target_col])
X = X.drop(
    columns=[col for col in X.columns
             if col.strip().lower() == "id"],
    errors="ignore"
)
X = X.select_dtypes(include="number")

y = df[target_col]

# 5. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Create the model
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)

# 7. Train the model
model.fit(X_train, y_train)

# 8. Make predictions
y_pred = model.predict(X_test)

# 9. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

# 10. Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 11. Test a new flower
sample = X_test.iloc[[0]]
prediction = model.predict(sample)

print("\nNew Flower Prediction:")
print("Predicted Species:", prediction[0])
# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("Iris Flower Classification - Confusion Matrix")

plt.tight_layout()
plt.show()
# Feature Importance
importance = model.feature_importances_

plt.figure(figsize=(8, 5))

plt.bar(X.columns, importance)

plt.xlabel("Flower Measurements")
plt.ylabel("Importance Score")
plt.title("Feature Importance in Iris Classification")

plt.xticks(rotation=20)
plt.tight_layout()
plt.show()