import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score


# --- Step 1: Load Preprocessed CSV ---
df = pd.read_csv("processed_features.csv")

# --- Step 2: Separate Features and Target ---
X = df.drop(columns=["Label"])
y = df["Label"]

# Ensure all column names are strings (just in case)
X.columns = X.columns.astype(str)

# --- Step 3: Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Step 4: Train Random Forest Classifier ---
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train, y_train)

print("✅ Random Forest trained successfully!")

# --- Step 5: Make Predictions ---
y_pred = rf.predict(X_test)

# --- Step 6: Evaluate Model ---
print("\n🔹 Accuracy:", accuracy_score(y_test, y_pred))

print("\n🔹 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n🔹 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --- Feature Importance ---
importances = rf.feature_importances_
feat_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\n🔍 Top 10 Feature Importances:")
print(feat_df.head(10))

# --- Cross-Validation Accuracy ---
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="accuracy")
print("\n📊 Cross-Validation Scores:", cv_scores)
print("📈 Mean CV Accuracy:", np.mean(cv_scores))

# --- ROC AUC (Binary only) ---
if len(np.unique(y)) == 2:
    y_proba = rf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print("\n🧬 ROC AUC Score:", auc)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.show()

# --- Confusion Matrix Heatmap ---
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Get predicted probabilities
y_proba = rf.predict_proba(X_test)

# Extract probability of being a scam (class 1)
scam_probs = y_proba[:, 1]

# Combine with predictions and actual labels
results_df = pd.DataFrame({
    "Actual Label": y_test.values,
    "Predicted Label": y_pred,
    "Scam Probability": scam_probs
})

# Optional: Sort by highest scam probability
results_df_sorted = results_df.sort_values(by="Scam Probability", ascending=False)

# Display top 10 most likely scams
print("\n🚨 Top 10 Most Likely Scams:")
print(results_df_sorted.head(10))

# --- Step 7: Get Scam Probabilities ---
# Assumes binary classification: 1 = Scam, 0 = Not Scam
scam_probs = rf.predict_proba(X_test)[:, 1]  # Probability of class 1 (Scam)

# --- Step 8: Create Results DataFrame ---
results_df = pd.DataFrame({
    "Actual Label": y_test.values,
    "Predicted Label": y_pred,
    "Scam Probability": scam_probs
})

# Optional: Add index from original dataset if needed
# results_df["Index"] = X_test.index

# --- Step 9: Save to CSV ---
results_df.to_csv("scam_predictions_with_probabilities.csv", index=False)

print("\n📁 Saved full prediction results to 'scam_predictions_with_probabilities.csv'")
