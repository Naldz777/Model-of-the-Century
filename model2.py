import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

# --- Load features ---
data = np.load("processed_features.npz")
X = data["X"]
y = data["y"]

# --- Infer dimensions (optional) ---
embedding_dim = 1050  # Replace with actual
onehot_dim = X.shape[1] - embedding_dim

# --- Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Train RF ---
rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
rf.fit(X_train, y_train)
print("✅ RF trained")

# --- Predict ---
y_pred = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1] if len(np.unique(y)) == 2 else None

# --- Metrics ---
print(f"\n🔹 Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\n🔹 Classification Report:")
print(classification_report(y_test, y_pred))
print("\n🔹 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# --- Feature Importance ---
feat_df = pd.DataFrame({
    "Feature": [f"embedding_{i}" for i in range(embedding_dim)] +
               [f"onehot_{i}" for i in range(onehot_dim)],
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n🔍 Top 10 Feature Importances:")
print(feat_df.head(10))

# --- Cross-Validation ---
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="accuracy")
print("\n📊 CV Scores:", cv_scores)
print(f"📈 Mean CV Accuracy: {np.mean(cv_scores):.4f}")

# --- ROC Curve ---
if y_proba is not None:
    auc = roc_auc_score(y_test, y_proba)
    print(f"\n🧬 ROC AUC Score: {auc:.4f}")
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
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# --- Save Predictions ---
results_df = pd.DataFrame({
    "Actual Label": y_test,
    "Predicted Label": y_pred
})
if y_proba is not None:
    results_df["Scam Probability"] = y_proba
    results_df_sorted = results_df.sort_values(by="Scam Probability", ascending=False)
    print("\n🚨 Top 10 Most Likely Scams:")
    print(results_df_sorted.head(10))

results_df.to_csv("scam_predictions_with_probabilities.csv", index=False)
print("\n📁 Saved prediction results to 'scam_predictions_with_probabilities.csv'")
