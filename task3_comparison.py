
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load dataset
df = pd.read_csv("bank.csv", sep=";")

print("Dataset rows:", len(df))

# Select features and target
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# First split: 80% training/validation and 20% testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: 60% training and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# Preprocessing
def create_preprocessing():
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

# Six candidate models
candidates = [
    ("KNN (k=3)", KNeighborsClassifier(n_neighbors=3)),
    ("KNN (k=5)", KNeighborsClassifier(n_neighbors=5)),
    ("KNN (k=9)", KNeighborsClassifier(n_neighbors=9)),
    ("Decision Tree (depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree (depth=5)", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree (depth=8)", DecisionTreeClassifier(max_depth=8, random_state=42))
]

results = []
trained_models = []

print("\n========== VALIDATION RESULTS ==========")

# Train and compare models using validation data
for name, classifier in candidates:

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    val_prob = model.predict_proba(X_val)[:, 1]

    val_f1 = f1_score(y_val, val_pred, zero_division=0)
    val_auc = roc_auc_score(y_val, val_prob)

    results.append({
        "Model": name,
        "Validation F1": round(val_f1, 3),
        "Validation ROC-AUC": round(val_auc, 3)
    })

    trained_models.append((name, model))

# Display comparison
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Select the model with the highest validation F1-score
best_index = max(
    range(len(results)),
    key=lambda i: results[i]["Validation F1"]
)

best_name, best_model = trained_models[best_index]

print("\n========== BEST MODEL SELECTION ==========")
print("Selected Model:", best_name)
print("Best Validation F1-score:",
      results[best_index]["Validation F1"])

# Evaluate selected model only on untouched test data
test_pred = best_model.predict(X_test)
test_prob = best_model.predict_proba(X_test)[:, 1]

print("\n========== FINAL TEST RESULTS ==========")
print("Selected Model:", best_name)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nPrecision:",
      round(precision_score(y_test, test_pred, zero_division=0), 3))

print("Recall:",
      round(recall_score(y_test, test_pred, zero_division=0), 3))

print("F1-score:",
      round(f1_score(y_test, test_pred, zero_division=0), 3))

print("ROC-AUC:",
      round(roc_auc_score(y_test, test_prob), 3))
