import os
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# ======== CONFIG ========
EXPECTED_DIM = 20# Change if your wav2vec embedding dim is different
# Updated to point at the populated folder
train_root = r'C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\BR_GROUP\A_8_20'
test_root = r'C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\IVECTORS_BRI_GMM_UBM\ivectors_test_ssl_npy_b_a_8_20'
output_csv = r'C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\PREDICT_BRI_A\8_20_LDA.csv'
# ======== LOAD TRAINING DATA ========
X_train = []
y_train = [] 

print("🔍 Loading training data...")
for label in os.listdir(train_root):
    label_path = os.path.join(train_root, label)
    if os.path.isdir(label_path):
        for file in os.listdir(label_path):
            if file.endswith('.npy'):
                vec_path = os.path.join(label_path, file)
                vec = np.load(vec_path)

                # Mean-pool if sequence length varies
                if vec.ndim == 2:
                    vec = vec.mean(axis=0)

                # Validate dimension
                if vec.shape[0] != EXPECTED_DIM:
                    print(f"⚠️ Skipping {vec_path} (wrong dim after pooling: {vec.shape})")
                    continue

                X_train.append(vec)
                y_train.append(label)

print(f"✅ Loaded {len(X_train)} training vectors")

# Guard against empty training set
if len(X_train) == 0:
    print("\nWARNING: No training vectors found in the configured training root.")
    print(f"Checked training root: {train_root}")

    # Try simple auto-detection: strip common prefixes (like 'A_' or 'B_') and look for matching sibling dirs
    parent = os.path.dirname(train_root)
    base = os.path.basename(train_root)
    alt_key = base
    if '_' in base:
        alt_key = base.split('_', 1)[-1]

    candidate = None
    try:
        for d in os.listdir(parent):
            if alt_key in d and d != base:
                cand = os.path.join(parent, d)
                # quick check for any .npy files anywhere under candidate
                for root_dir, _, files in os.walk(cand):
                    if any(f.endswith('.npy') for f in files):
                        candidate = cand
                        break
                if candidate:
                    break
    except Exception:
        candidate = None

    if candidate:
        print(f"Found candidate training directory: {candidate}. Reloading from there.")
        train_root = candidate
        # reload X_train/y_train
        X_train = []
        y_train = []
        for label in os.listdir(train_root):
            label_path = os.path.join(train_root, label)
            if os.path.isdir(label_path):
                for file in os.listdir(label_path):
                    if file.endswith('.npy'):
                        vec_path = os.path.join(label_path, file)
                        vec = np.load(vec_path)
                        if vec.ndim == 2:
                            vec = vec.mean(axis=0)
                        if vec.shape[0] != EXPECTED_DIM:
                            continue
                        X_train.append(vec)
                        y_train.append(label)

    if len(X_train) == 0:
        print("\nERROR: Still no training vectors after auto-detect.")
        print("Please ensure the directory contains subfolders with .npy vectors, or adjust `train_root` and `EXPECTED_DIM`.")
        try:
            entries = os.listdir(train_root)
            print("Contents of training root (first 20 entries):")
            for e in entries[:20]:
                print(" - ", e)
        except Exception as ex:
            print("Could not list training root:", ex)
        raise SystemExit(1)

X_train = np.stack(X_train)
y_train = np.array(y_train)

# ======== TRAIN LDA ========
print("🧠 Training LDA model...")
lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)

# ======== LOAD TEST DATA & PREDICT ========
results = []
print("🔍 Predicting test data...")
for file in os.listdir(test_root):
    if file.endswith('.npy'):
        uttid = file.replace('.npy', '')
        vec = np.load(os.path.join(test_root, file))

        # Mean-pool if needed
        if vec.ndim == 2:
            vec = vec.mean(axis=0)

        if vec.shape[0] != EXPECTED_DIM:
            print(f"⚠️ Skipping test vector {file} (wrong dim after pooling: {vec.shape})")
            continue

        score = lda.predict([vec])[0]
        results.append({'uttid': uttid, 'predicted_score': score})

# ======== SAVE TO CSV ========
df = pd.DataFrame(results)
df.to_csv(output_csv, index=False)
print(f"✅ Predictions saved to: {output_csv}")
