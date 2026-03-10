import os
import numpy as np
from kaldiio import WriteHelper
import re

def clean_id(s):
    # Replace illegal characters with underscores
    return re.sub(r'[^\w\-]', '_', s)

def convert_npy_to_kaldi(npy_dir, data_dir, ark_file, scp_file):
    os.makedirs(data_dir, exist_ok=True)
    utt2spk = []

    ark_scp_spec = f"ark,scp:{ark_file},{scp_file}"

    with WriteHelper(ark_scp_spec) as writer:
        for phoneme in sorted(os.listdir(npy_dir)):
            phoneme_path = os.path.join(npy_dir, phoneme)
            if not os.path.isdir(phoneme_path):
                continue
            clean_phoneme = clean_id(phoneme)  # speaker ID
            for fname in sorted(os.listdir(phoneme_path)):
                if not fname.endswith('.npy'):
                    continue

                base = fname.replace('.npy', '')
                utt_id = clean_id(f"{phoneme}_{base}")
                spk_id = clean_phoneme
                npy_path = os.path.join(phoneme_path, fname)
                feat = np.load(npy_path)

                writer[utt_id] = feat
                utt2spk.append(f"{utt_id} {spk_id}")

    # Write utt2spk
    with open(os.path.join(data_dir, "utt2spk"), "w") as f:
        f.write("\n".join(utt2spk) + "\n")

    # Generate spk2utt
    os.system(f"utils/utt2spk_to_spk2utt.pl {data_dir}/utt2spk > {data_dir}/spk2utt")

    print(f"[✔] Done: Converted {npy_dir} to {ark_file}, {scp_file}")

# Call for train and test
convert_npy_to_kaldi(
    npy_dir="digit/train",
    data_dir="data/train_ssl",
    ark_file="data/train_ssl/feats.ark",
    scp_file="data/train_ssl/feats.scp"
)

convert_npy_to_kaldi(
    npy_dir="digit/test",
    data_dir="data/test_ssl",
    ark_file="data/test_ssl/feats.ark",
    scp_file="data/test_ssl/feats.scp"
)
