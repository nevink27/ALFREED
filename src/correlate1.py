import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score
import numpy as np

# === Step 1: Load the files ===
true_df = pd.read_csv(
    r"C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT7\utt_scores.csv"
)  # utt_id, total_score
pred_df = pd.read_csv(r"C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\PREDICT_BRI_A\8_20_MLP.csv")  # uttid, predicted_score

# === Step 2: Normalize utt_id ===
true_df["utt_id"] = true_df["utt_id"].astype(str).str.zfill(9)
pred_df["uttid"] = pred_df["uttid"].astype(str)
pred_df["utt_id"] = pred_df["uttid"].str.extract(r"(\d{9})")

# === Step 3: Clean predicted_score ===
pred_df = pred_df[pd.to_numeric(pred_df["predicted_score"], errors="coerce").notnull()]
pred_df["predicted_score"] = pred_df["predicted_score"].astype(float).round(1)

# === Step 4: Merge ===
merged = pd.merge(true_df, pred_df, on="utt_id")

# === Step 5: Prepare ===
merged["total_score"] = pd.to_numeric(merged["total_score"], errors="coerce")
merged = merged.dropna(subset=["total_score", "predicted_score"])

y_true = merged["total_score"].values
y_pred = merged["predicted_score"].values

# === Step 6: Metrics ===
pearson_corr, spearman_corr = np.nan, np.nan

if np.var(y_true) > 0 and np.var(y_pred) > 0:
    try:
        pearson_corr, _ = pearsonr(y_true, y_pred)
    except Exception:
        pearson_corr = np.nan
    try:
        spearman_corr, _ = spearmanr(y_true, y_pred)
    except Exception:
        spearman_corr = np.nan

mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred)

# === Step 7: Print results ===
print(f"✅ Total matched predictions: {len(y_true)}")
print(f"📊 Pearson correlation: {pearson_corr:.3f}" if not np.isnan(pearson_corr) else "📊 Pearson correlation: nan")
print(f"📈 Spearman correlation: {spearman_corr:.3f}" if not np.isnan(spearman_corr) else "📈 Spearman correlation: nan")
print(f"⚡ MSE: {mse:.3f}")
print(f"⚡ RMSE: {rmse:.3f}")
print(f"⚡ MAE: {mae:.3f}")

# === Optional: Classification accuracy if discrete ===
unique_preds = np.unique(y_pred)
if np.all(unique_preds == unique_preds.astype(int)) and len(unique_preds) < 20:
    acc = accuracy_score(y_true, y_pred)
    print(f"📊 Prediction Accuracy: {acc * 100:.2f}%")
