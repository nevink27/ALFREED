# ALFreeD: Alignment-Free Deviation Modeling for Pronunciation Assessment

**Teacher-Guided Few-Shot Automatic Pronunciation Assessment via Alignment-Free Deviation Modeling**  
*Anonymous submission to Interspeech 2026*

---

## Overview

ALFreeD is an alignment-free automatic pronunciation assessment (APA) framework for L2 learners. Instead of relying on canonical phoneme boundaries or forced alignment, it quantifies pronunciation quality by measuring the **deviation between learner and teacher utterances** directly in HuBERT's representation space.

- Uses a **teacher utterance** as a reference — no canonical phoneme transcriptions needed
- **DTW** aligns teacher and learner HuBERT embeddings via cosine distance
- **i-vector** framework (UBM + Total Variability) converts deviation sequences into fixed-dimensional embeddings
- **MLP** classifier trained with minimal labeled data predicts utterance-level pronunciation scores
- Achieves Pearson r = **0.74** on SpeechOcean762 with 2500 labeled samples — competitive with fully supervised E2E models (3M: 0.76)
- With only **300 labeled samples**, achieves r = 0.68 — a relative improvement of **9.7%** over the GOP baseline

---

## Repository Structure

```
ALFreeD/
├── README.md                        ← This file
├── requirements.txt                 ← Python dependencies
│
├── src/                             ← Core Python source files
│   ├── dist1.py                     ← DTW cosine deviation computation (fastdtw)
│   ├── classifier1.py               ← LDA classifier: i-vectors → predicted scores CSV
│   ├── mlp.py                       ← MLP classifier: i-vectors → predicted scores CSV
│   └── correlate1.py                ← Pearson / Spearman / MSE / MAE evaluation
│
├── scripts/                         ← Kaldi i-vector training and extraction pipeline
│   ├── cmd.sh                       ← Kaldi job submission config
│   ├── path.sh                      ← Kaldi environment paths (set KALDI_ROOT here)
│   ├── parse_options.sh             ← CLI argument parser (Johns Hopkins)
│   ├── run.pl                       ← Local parallel job runner (Perl)
│   │
│   ├── py_files/                    ← Python helpers for Kaldi data prep
│   │   ├── ark1.py                  ← Convert deviation .npy → Kaldi ark/scp + utt2spk
│   │   ├── create.py                ← Create dummy VAD files from feats.scp
│   │   └── npy.py                   ← Convert i-vector ark → per-utterance .npy files
│   │
│   ├── conf/                        ← Feature and model config files
│   │   ├── raw_feat.conf            ← Feature type: raw SSL features
│   │   ├── ssl_feats.conf           ← SSL feature options (no compression)
│   │   ├── ivector.conf             ← i-vector extractor hyperparameters
│   │   ├── mfcc.conf                ← MFCC config (16 kHz, 13 ceps)
│   │   └── vad.conf                 ← VAD energy thresholds
│   │
│   ├── sid/                         ← Speaker ID / i-vector Kaldi scripts
│   │   ├── train_diag_ubm_mini.sh   ← Train diagonal GMM-UBM
│   │   ├── train_full_ubm_mini.sh   ← Train full GMM-UBM
│   │   ├── train_ivector_extractor.sh ← Train total variability matrix
│   │   ├── extract.sh               ← Extract train i-vectors
│   │   ├── extract1.sh              ← Extract test i-vectors
│   │   └── ...
│   │
│   ├── steps/                       ← Kaldi recipe steps
│   ├── utils/                       ← Kaldi utilities (split_data.sh, etc.)
│   └── mfcc/                        ← MFCC ark/scp reference files (train & test)
│
├── data/
│   └── README.md                    ← Dataset download and preparation instructions
│
├── results/
│   └── sample_outputs.md            ← Full results: baselines, layer-wise, GMM heatmap
│
└── docs/
    ├── method.md                    ← Detailed method description
    └── paper.pdf                    ← Interspeech 2026 submission (ALFreeD)
```

---

## Installation

```bash
git clone https://github.com/<your-username>/ALFreeD.git
cd ALFreeD
pip install -r requirements.txt
```

Kaldi must be installed and `KALDI_ROOT` set in `scripts/path.sh`.

---

## Quickstart

### 1. Prepare Data

See `data/README.md` for instructions on downloading SpeechOcean762 and extracting HuBERT embeddings.

### 2. Compute DTW Deviation Scores

Edit the paths at the top of `src/dist1.py`:

```python
tts_folder    = "/path/to/hubert_embeddings/train/teacher"
learner_folder = "/path/to/hubert_embeddings/train/learner"
out_folder    = "GMM-UBM"
```

Then run:

```bash
python src/dist1.py
```

Deviation sequences are saved as `.npy` files (shape `[T, 1]`) in `GMM-UBM/`.

### 3. Kaldi i-Vector Pipeline

```bash
# Step 1 — Convert .npy → Kaldi ark/scp
python scripts/py_files/ark1.py

# Step 2 — Prepare Kaldi data split
utils/split_data.sh data/train_ssl 1

# Step 3 — Create dummy VAD files
python scripts/py_files/create.py

# Step 4 — Train diagonal GMM-UBM (best: K=32)
sid/train_diag_ubm_mini.sh --nj 1 data/train_ssl 32 exp/diag_ubm_ssl_32

# Step 5 — Train full GMM-UBM
sid/train_full_ubm_mini.sh --nj 1 data/train_ssl_feats exp/diag_ubm_ssl_32 exp/full_ubm_ssl

# Step 6 — Train i-vector extractor (5 EM iterations)
sid/train_ivector_extractor.sh --nj 1 --num-processes 1 --num-iters 5 \
    exp/full_ubm_ssl/final.ubm data/train_ssl_feats exp/extractor_ssl

# Step 7 — Extract i-vectors
./sid/extract.sh    # train set
./sid/extract1.sh   # test set

# Step 8 — Convert ark → .npy
python scripts/py_files/npy.py
```

### 4. Classify and Evaluate

```bash
# LDA classifier
python src/classifier1.py

# MLP classifier
python src/mlp.py

# Pearson / Spearman / MSE / MAE evaluation
python src/correlate1.py
```

---

## Model Architecture

| Component | Description |
|---|---|
| Acoustic Encoder | Pretrained HuBERT-base (`facebook/hubert-base-ls960`), frozen, **Layer 7** (dim=768) |
| Alignment | DTW on pairwise cosine distance matrix — no forced alignment, no canonical phonemes |
| Deviation | Per-learner-frame averaged cosine distance δ_j along the DTW path |
| UBM | Diagonal-covariance GMM, **K=32** components, trained on teacher–learner deviations |
| i-vector | Total variability matrix V; posterior estimate w_u ∈ R^r, best at **r=10** |
| Classifier | 2-layer MLP (ReLU, Adam, cross-entropy) trained on labeled scores only |
| Metric | Pearson correlation (utterance level) |

---

## Results

### Comparison with Baselines (SpeechOcean762, HuBERT Layer 7)

| | Baselines | | | | Proposed ALFreeD (Few-Shot) | | | | |
|---|---|---|---|---|---|---|---|---|---|
| | GOP | GOPT | 3M | HiPAMA | 300 | 500 | 1000 | 2000 | 2500 |
| Pearson r | 0.62 | 0.71 | **0.76** | 0.73 | 0.68 | 0.69 | 0.71 | 0.72 | **0.74** |

Key takeaways:
- **300 labeled** → r=0.68, **+9.7% over GOP**
- **1000 labeled** → r=0.71, on par with GOPT
- **2000 labeled** → r=0.72, approaching HiPAMA (0.73)
- **2500 labeled** → r=0.74, competitive with 3M (0.76), which requires full supervision + alignments

### Layer-wise Analysis (HuBERT-base)

Performance peaks at **Layer 7**. Lower layers capture acoustic/speaker features; upper layers encode abstract linguistic patterns that reduce sensitivity to pronunciation differences.

| Layers 1–3 | Layers 4–6 | **Layer 7 (best)** | Layers 8–12 |
|---|---|---|---|
| ~0.50–0.60 | ~0.62–0.70 | **0.74** | ~0.71–0.73 |

### Best GMM Configuration

Best Pearson r = **0.74** is achieved with **K=32 GMM components** and **deviation embedding dimension = 10**.

See `results/sample_outputs.md` for the full heatmap.

---

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `EXPECTED_DIM` | 20 | i-vector dimensionality (set in `classifier1.py`, `mlp.py`) |
| HuBERT layer | 7 | Best performing transformer layer |
| GMM components (K) | 32 | Number of UBM Gaussian components (search range: 4, 8, 16, 32, 64) |
| Best i-vec dim (r) | 10 | Best deviation embedding dimension (search range: 5, 10, 20, 30, 50, 100) |
| MLP hidden sizes | (256, 128) | Hidden layer sizes |
| `--num-iters` | 5 | EM iterations for i-vector extractor training |
| Labeled utterances | 300–2500 | Training set size (balanced across 10 rating levels) |

---

## Citation

```bibtex
@inproceedings{alfreed2026interspeech,
  title     = {ALFreeD: Teacher-Guided Few-Shot Pronunciation Assessment via Alignment-Free Deviation Modeling},
  booktitle = {Interspeech 2026},
  year      = {2026}
}
```
