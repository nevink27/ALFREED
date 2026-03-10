# ALFreeD Method Documentation

## System Overview

ALFreeD (Alignment-Free Deviation Modeling) assesses L2 pronunciation quality by measuring
structured deviation between learner and teacher utterances in HuBERT's representation space,
without requiring canonical phoneme boundaries or forced alignment.

## Pipeline (Figure 1 from paper)

```
Teacher Audio ──┐
                ├──► HuBERT-base (Layer 7, frozen)
Learner Audio ──┘         │
                           ▼
              Learner-Aligned Deviation Scores Extraction
              (DTW on cosine distance → per-learner-frame δ_j)
                           │
                           ▼
              Deviation Vector Computation
              ┌─────────────────────────────────────┐
              │  UBM: Diagonal GMM, K=32 components │
              │  (trained on teacher deviations)     │
              │  Total Variability Matrix V          │
              │  → i-vector w_u  (best: dim=10)      │
              └─────────────────────────────────────┘
                           │
                           ▼
              Pronunciation Score Prediction
              (MLP: 2 FC layers, ReLU, softmax)
                           │
                           ▼
              Pronunciation Score (0–10)
              Evaluated: Pearson correlation
```

## Components

### 1. Acoustic Representation (HuBERT)

- Model: `facebook/hubert-base-ls960` (frozen, no fine-tuning)
- Input: raw 16 kHz waveform
- Output: frame-level embeddings, shape `[T, 768]`
- Frame shift: 20 ms
- Layer used: **Layer 7** (empirically best; see layer-wise results)

### 2. Teacher-Learner Representational Space (Section 3.2)

To motivate the DTW alignment approach, we analyzed the shared HuBERT representation space of teacher (native English) and learner utterances using t-SNE visualization across Manner of Articulation (MOA) and vowel categories.

Key findings (Figure 2 in paper):
- **Same-phoneme** representations from teacher and learner cluster closely together
- **Different phonemes** deviate from each other in the shared space
- Within the same phoneme category, teacher and learner representations show separation
- This separation is consistent across MOA categories (Stops, Affricates, Fricatives, Approximants, Nasals) and all vowel categories (High, Mid, Low)

These observations confirm that teacher representations can reliably guide detection of learner speech deviations, motivating the alignment-free deviation approach.

### 3. Learner-Aligned Deviation Scores Extraction (Algorithm 1)

```
Input:  Teacher embeddings T = {t_i}_{i=1}^{D_T}
        Learner embeddings L = {l_j}_{j=1}^{D_L}
Output: Deviation sequence Δ = {δ_j}_{j=1}^{D_L}

1. Compute cosine distance matrix:
   D(i,j) = 1 - (t_i^T l_j) / (||t_i|| ||l_j||)

2. Obtain optimal alignment path P = {(i_k, j_k)}_{k=1}^K using DTW
   subject to: Boundary, Monotonicity, Continuity constraints

3. For each learner frame j:
   I(j) = {i_k | (i_k, j_k) ∈ P, j_k = j}
   δ_j  = (1/|I(j)|) * Σ_{i ∈ I(j)} D(i, j)

4. Output Δ = {δ_j}_{j=1}^{D_L}
```

Implemented in `src/dist1.py` using `fastdtw`.

Many-to-one alignments are handled by averaging cosine distances of all teacher frames mapped to each learner frame.

### 4. Deviation Vector Computation (i-vector Framework)

**Teacher's Pronunciation Deviation Modeling (UBM):**

A diagonal-covariance GMM with K=32 components trained on deviation scores computed between teacher utterances. This models the statistical distribution of teacher-to-teacher deviations — representing good pronunciation quality.

Parameters: {μ_k, σ_k, λ_k}_{k=1}^K, diagonal covariance Σ = diag(σ_1,...,σ_K), mean supervector m = [μ_1,...,μ_K]^T

**Learner Deviation Vector Modeling:**

The deviation supervector is modeled as:
```
M_u = m + V w_u + ε_u
```
where V is the deviation variability matrix, w_u ∈ R^r is the learner deviation vector, and ε_u ~ N(0, Σ).

V is estimated using teacher–learner deviation sequences to capture pronunciation quality-related variability.

**Utterance-Level Statistics:**

Given deviation sequence Δ_u, posterior probabilities γ_{k,j} = p(k | δ_j) are computed using the UBM.

```
N_k = Σ_j γ_{k,j}          (zeroth order)
F_k = Σ_j γ_{k,j} δ_j      (first order)
N = diag(N_1,...,N_K),  F = [F_1,...,F_K]^T
```

**Posterior i-vector estimate:**
```
w_u = (I + V^T Σ^{-1} N V)^{-1} V^T Σ^{-1} F
```

Implemented via Kaldi's `sid/` scripts.

### 5. Pronunciation Score Prediction

- **MLP** (`src/mlp.py`): `sklearn.neural_network.MLPClassifier`, hidden layers (256, 128), ReLU, Adam, StandardScaler, early stopping
- **LDA** (`src/classifier1.py`): `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`
- **Evaluation** (`src/correlate1.py`): Pearson r, Spearman r, MSE, RMSE, MAE

Only MLP parameters are optimized using labeled pronunciation ratings. All preceding components (HuBERT, DTW, UBM, Total Variability matrix) operate without labeled supervision.

## Training Details

| Parameter | Value |
|---|---|
| HuBERT layer | 7 |
| DTW distance | Cosine |
| GMM components (K) | Search: {4, 8, 16, 32, 64} — best: **32** |
| i-vector dimension (r) | Search: {5, 10, 20, 30, 50, 100} — best: **10** |
| i-vector EM iterations | 5 |
| MLP hidden sizes | (256, 128) |
| MLP activation | ReLU |
| MLP optimizer | Adam |
| MLP early stopping patience | 20 |
| Labeled training utterances | {300, 500, 1000, 2000, 2500} |
| Class balancing | Uniform sampling across 10 rating levels |
| Dataset | SpeechOcean762 (5000 utts, 250 Mandarin L2 speakers) |
| Evaluation metric | Pearson correlation (utterance-level) |

## Why Alignment-Free?

Conventional APA relies on forced alignment to canonical phoneme boundaries. This fails when:
- L2 learners produce substitutions, insertions, or deletions
- Non-native phoneme boundaries deviate substantially from expected patterns
- Manual phoneme annotations are unavailable

ALFreeD avoids this entirely by aligning directly in HuBERT's learned representation space via DTW — no phoneme transcriptions required, no boundary assumptions made.

## Future Work

Phonetic-level deviation modeling for finer-grained pronunciation assessment.
