import os
import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import cosine
from collections import defaultdict

# ------------------ Utility ------------------
def l2_normalize(x, eps=1e-10):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)

# ------------------ Core function ------------------
def compute_dtw_cosine_tts_aligned(learner_emb, tts_emb):
    """
    Compute DTW cosine distances aligned exactly to TTS frames.
    Returns shape: (T_tts, 1)
    """

    # L2 normalize embeddings (CRITICAL)
    learner_emb = l2_normalize(learner_emb)
    tts_emb = l2_normalize(tts_emb)

    # DTW alignment using cosine distance
    _, path = fastdtw(learner_emb, tts_emb, dist=cosine)

    # Collect distances per TTS frame
    tts_frame_dists = defaultdict(list)

    for i, j in path:
        # cosine distance = 1 - dot product (since normalized)
        d = 1.0 - np.dot(learner_emb[i], tts_emb[j])
        tts_frame_dists[j].append(d)

    T_tts = tts_emb.shape[0]
    cosine_distances = np.zeros(T_tts, dtype=np.float32)

    for j in range(T_tts):
        if j in tts_frame_dists:
            cosine_distances[j] = np.mean(tts_frame_dists[j])
        else:
            cosine_distances[j] = 0.0  # very rare

    return cosine_distances[:, np.newaxis]  # (T_tts, 1)

# ------------------ Paths ------------------
tts_folder = r"C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\hubert_embeddings\train\american"
learner_folder = r"C:\Users\NEVIN K MATHEW\OneDrive\Desktop\IIIT\PROJECT8\hubert_embeddings\train\british"
out_folder = "GMM-UBM"

os.makedirs(out_folder, exist_ok=True)

# ------------------ Batch processing ------------------
tts_files = sorted(os.listdir(tts_folder))
learner_files = set(os.listdir(learner_folder))

processed, skipped = 0, 0

for tts_file in tts_files:
    if not tts_file.endswith(".npy"):
        continue

    utt_id = os.path.splitext(tts_file)[0]
    learner_file = utt_id + ".npy"

    if learner_file not in learner_files:
        print(f"⚠️ Skipping {utt_id}, no learner match found.")
        skipped += 1
        continue

    # Load embeddings
    tts_emb = np.load(os.path.join(tts_folder, tts_file))
    learner_emb = np.load(os.path.join(learner_folder, learner_file))

    # Compute DTW-aligned cosine distances
    cosine_distances = compute_dtw_cosine_tts_aligned(
        learner_emb, tts_emb
    )

    # Save output
    out_path = os.path.join(out_folder, f"{utt_id}.npy")
    np.save(out_path, cosine_distances)

    processed += 1
    if processed % 100 == 0:
        print(f"✅ Processed {processed} utterances...")

print("\nFinished!")
print(f"Total processed: {processed}")
print(f"Total skipped (no learner match): {skipped}")
