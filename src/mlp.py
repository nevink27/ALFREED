import os
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ======== CONFIG ========
EXPECTED_DIM = 20  # change if needed

train_root = r'C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\BR_GROUP\A_8_20'
test_root  = r'C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\IVECTORS_BRI_GMM_UBM\ivectors_test_ssl_npy_b_a_8_20'
output_csv = r'C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\PREDICT_BRI_A\8_20_MLP.csv'

# ======== LOAD TRAINING DATA ========
X_train, y_train = [], []

print("🔍 Loading training data...")
for label in os.listdir(train_root):
    label_path = os.path.join(train_root, label)
    if os.path.isdir(label_path):
        for file in os.listdir(label_path):
            if file.endswith('.npy'):
                vec = np.load(os.path.join(label_path, file))

                # mean-pool if (T, D)
                if vec.ndim == 2:
                    vec = vec.mean(axis=0)

                if vec.shape[0] != EXPECTED_DIM:
                    print(f"⚠️ Skipping {file} (dim={vec.shape})")
                    continue

                X_train.append(vec)
                y_train.append(label)

if len(X_train) == 0:
    raise RuntimeError("❌ No training vectors found")

X_train = np.stack(X_train)
y_train = np.array(y_train)

print(f"✅ Loaded {len(X_train)} training vectors")

# ======== LABEL ENCODING ========
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)

# ======== MLP MODEL ========
print("🧠 Training MLP model...")

mlp = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=20
    ))
])

mlp.fit(X_train, y_train_enc)

# ======== LOAD TEST DATA & PREDICT ========
results = []
print("🔍 Predicting test data...")

for file in os.listdir(test_root):
    if file.endswith('.npy'):
        uttid = file.replace('.npy', '')
        vec = np.load(os.path.join(test_root, file))

        if vec.ndim == 2:
            vec = vec.mean(axis=0)

        if vec.shape[0] != EXPECTED_DIM:
            print(f"⚠️ Skipping {file} (dim={vec.shape})")
            continue

        pred_enc = mlp.predict([vec])[0]
        pred_label = le.inverse_transform([pred_enc])[0]

        results.append({
            "uttid": uttid,
            "predicted_score": pred_label
        })

# ======== SAVE TO CSV ========
df = pd.DataFrame(results)
df.to_csv(output_csv, index=False)
print(f"✅ Predictions saved to: {output_csv}")
