# Data

This directory contains dataset preparation instructions. Do NOT upload large audio files to this repository.

---

## Dataset Used

### SpeechOcean762 (Train + Test)
- **Source**: [https://www.openslr.org/101/](https://www.openslr.org/101/)
- **Size**: 5,000 utterances, ~6 hours, 250 Mandarin-speaking L2 English learners
- **Split**: 2,500 train / 2,500 test
- **Labels**: Utterance-level pronunciation accuracy score (0–10), median of 5 expert annotators
- **Speakers**: Children and adults, balanced gender distribution; each learner reads 20 prompted sentences

```bash
wget https://www.openslr.org/resources/101/speechocean762.tar.gz
tar -xzf speechocean762.tar.gz
```

---

## HuBERT Embedding Extraction

Extract frame-level HuBERT embeddings from both teacher and learner audio files.

- Model: `facebook/hubert-base-ls960` (frozen)
- Layer: **Layer 7** (best performing; see `results/sample_outputs.md`)
- Output shape per utterance: `[T, 768]` where T = number of 20 ms frames

Organize embeddings as:
```
/path/to/hubert_embeddings/
    train/
        teacher/    ← TTS / native reference .npy files
        learner/    ← L2 learner .npy files
    test/
        teacher/
        learner/
```

---

## Step-by-Step Pipeline

**Step 1** — Compute DTW deviation sequences and convert to Kaldi format:
```bash
python src/dist1.py               # produces GMM-UBM/*.npy deviation sequences
python scripts/py_files/ark1.py   # converts .npy → ark/scp + utt2spk/spk2utt
```

**Step 2** — Prepare Kaldi data split:
```bash
utils/split_data.sh data/train_ssl 1
```
> Even with `nj=1`, Kaldi scripts require this split folder to exist.

**Step 3** — Create dummy VAD files:
```bash
python scripts/py_files/create.py
```

**Step 4** — Train diagonal GMM-UBM (K=32 for best results):
```bash
sid/train_diag_ubm_mini.sh --nj 1 data/train_ssl 32 exp/diag_ubm_ssl_32
```

**Step 5** — Train full GMM-UBM:
```bash
sid/train_full_ubm_mini.sh --nj 1 data/train_ssl_feats exp/diag_ubm_ssl_32 exp/full_ubm_ssl
```

**Step 6** — Train i-vector extractor (Total Variability matrix, 5 EM iterations):
```bash
sid/train_ivector_extractor.sh --nj 1 --num-processes 1 --num-iters 5 \
    exp/full_ubm_ssl/final.ubm data/train_ssl_feats exp/extractor_ssl
```

**Step 7** — Extract i-vectors:
```bash
./sid/extract.sh    # train i-vector extraction
./sid/extract1.sh   # test i-vector extraction
```

**Step 8** — Convert i-vector ark → .npy:
```bash
python scripts/py_files/npy.py
```

---

## Expected Directory Layout After Setup

```
data/
├── train_ssl/
│   ├── feats.ark
│   ├── feats.scp
│   ├── utt2spk
│   └── spk2utt
├── train_ssl_feats/
│   ├── feats.scp
│   ├── vad.ark
│   └── vad.scp
└── test_ssl/
    ├── feats.ark
    └── feats.scp

exp/
├── diag_ubm_ssl_32/
├── full_ubm_ssl/
│   └── final.ubm
├── extractor_ssl/
├── ivectors_train_ssl/
│   └── ivector.1.ark
└── ivectors_test_ssl/
    └── ivector.1.ark

ivectors_train_ssl_npy/    ← output of npy.py (train)
ivectors_test_ssl_npy/     ← output of npy.py (test)
```
