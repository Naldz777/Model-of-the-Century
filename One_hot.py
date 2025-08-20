import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# --- Load CSV with fallback encoding ---
try:
    df = pd.read_csv('Scam_Convo_Pre_Process.csv', encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv('Scam_Convo_Pre_Process.csv', encoding='latin-1')

# --- Validate embedding column ---
if 'embedding' not in df.columns:
    raise ValueError("❌ The dataset must contain an 'embedding' column.")

# --- Convert stringified embeddings to numeric arrays ---
df['embedding'] = df['embedding'].apply(lambda x: np.array(eval(x)) if isinstance(x, str) else np.array(x))

# --- Define categorical columns ---
categorical_columns = ['Person_A_Emotion', 'Person_B_Emotion', 'Topic_Classification']

# --- Check for missing categorical columns ---
missing = [col for col in categorical_columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

# --- One-hot encode categorical variables ---
encoder = OneHotEncoder(sparse_output=False)
encoded_array = encoder.fit_transform(df[categorical_columns])
encoded_df = pd.DataFrame(
    encoded_array,
    columns=encoder.get_feature_names_out(categorical_columns),
    index=df.index
)

# --- Stack embeddings into matrix ---
embedding_matrix = np.vstack(df['embedding'].values)

# --- Combine embeddings + one-hot encoded features ---
X = np.hstack([embedding_matrix, encoded_df.values])
y = df['Label'].values  # Replace 'Label' with your actual target column name

# --- Save as .npz ---
np.savez("processed_features.npz", X=X, y=y)
print("💾 Saved final feature matrix to 'processed_features.npz'")

# --- Save as .csv with meaningful headers ---
# Create embedding column names
embedding_cols = [f'embedding_{i}' for i in range(embedding_matrix.shape[1])]

# Combine all column names
final_columns = embedding_cols + list(encoded_df.columns)

# Create final DataFrame
full_df = pd.DataFrame(X, columns=final_columns)
full_df['Label'] = y

# Save to CSV
full_df.to_csv("processed_features.csv", index=False)
print("📄 Saved final feature matrix to 'processed_features.csv'")
print("✅ Final Feature Matrix Shape:", X.shape)
print("   - Embedding dimensions:", embedding_matrix.shape[1])
print("   - One-hot categorical features:", encoded_df.shape[1])
print("   - Total features:", X.shape[1])
