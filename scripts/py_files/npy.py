import kaldiio
import numpy as np
import os

# Path to ivector.ark file
ark_path = 'exp/ivectors_test_ssl/ivector.1.ark'
scp_path = 'exp/ivectors_test_ssl/ivector.scp'
output_npy_dir = 'ivectors_test_ssl_npy'

# Create output directory
os.makedirs(output_npy_dir, exist_ok=True)

# Read i-vectors using kaldiio
ark_reader = kaldiio.load_ark(ark_path)

# Save each utt's i-vector as a separate .npy file
for utt_id, vec in ark_reader:
    np.save(f"{output_npy_dir}/{utt_id}.npy", vec)

print(f"Saved i-vectors as .npy files in: {output_npy_dir}")
