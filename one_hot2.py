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
df['embedding'] = df['embedding'].apply(lambda x: np.array(eval(x), dtype=np.float32))

# --- Define categorical columns ---
categorical_columns = ['Person_A_Emotion', 'Person_B_Emotion', 'Topic_Classification']
missing = [col for col in categorical_columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

# --- One-hot encode categorical variables ---
encoder = OneHotEncoder(sparse_output=False)
encoded_array = encoder.fit_transform(df[categorical_columns])
df['onehot'] = [np.array(row, dtype=np.float32) for row in encoded_array]

# --- Combine embeddings + one-hot features ---
X = np.array([np.concatenate([emb, onehot]) for emb, onehot in zip(df['embedding'], df['onehot'])])
y = df['Label'].values  # Replace with actual target column

# --- Save to .npz ---
np.savez("processed_features.npz", X=X, y=y)
print("💾 Saved feature matrix to 'processed_features.npz'")
