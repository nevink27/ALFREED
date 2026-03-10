# Sample Results and Analysis

## Baseline Comparison (SpeechOcean762, HuBERT Layer 7)

Table 1 from the paper — Pearson correlation comparison of proposed ALFreeD with baselines:

| | Baselines | | | | Proposed (Few-Shot Setting) | | | | |
|---|---|---|---|---|---|---|---|---|---|
| | GOP | GOPT | 3M | HiPAMA | 300 | 500 | 1000 | 2000 | 2500 |
| Pearson r | 0.62 | 0.71 | **0.76** | 0.73 | 0.68 | 0.69 | 0.71 | 0.72 | **0.74** |

### Baselines Description

- **GOP** [24]: Widely used unsupervised baseline. Measures pronunciation quality based on phoneme posterior probabilities from ASR acoustic models.
- **GOPT** [12]: Transformer-based E2E pronunciation assessment model predicting scores directly from speech representations.
- **3M** [13]: Multi-task learning framework jointly modeling pronunciation assessment and auxiliary pronunciation-related tasks.
- **HiPAMA** [14]: End-to-end pronunciation assessment using hierarchical phoneme-aware modeling for scoring.

### Analysis

- With **300 labeled samples**, ALFreeD achieves r=0.68 → **9.7% relative improvement** over GOP (0.62).
- With **1000 labeled samples**, performance reaches r=0.71 — **comparable to GOPT**.
- With **2000 labeled samples**, r=0.72 — **approaching HiPAMA** (0.73).
- With the full **2500 labeled samples**, r=0.74 — **on par with 3M** (0.76), which requires full supervision and forced alignments.

These results confirm that explicit modeling of teacher–learner pronunciation deviations provides a strong signal, allowing competitive performance with significantly fewer labeled samples.

---

## Layer-wise Analysis of HuBERT Representations (Figure 3)

Pearson correlation obtained using embeddings from all 12 transformer layers of HuBERT-base, for varying numbers of labeled samples {300, 500, 1000, 2000, 2500}.

- Performance **gradually improves** from lower layers and reaches its **maximum at Layer 7**
- A **slight decline** is observed beyond Layer 7
- The trend is consistent across all labeled data settings

| Layer | Behavior |
|---|---|
| 1–4 | Capture acoustic/spectral structure and speaker variability — less informative for APA |
| 5–6 | Increasingly phonetic; performance rises |
| **7 (best)** | **Optimal balance of acoustic and phonetic information → highest correlation** |
| 8–12 | More abstract linguistic patterns; reduced sensitivity to fine-grained pronunciation differences |

---

## Effect of GMM Components and Deviation Embedding Dimension (Figure 4)

Full heatmap of Pearson correlation across:
- GMM components K ∈ {4, 8, 16, 32, 64}
- Deviation embedding dimension ∈ {5, 10, 20, 30, 50, 100}

| K \ dim | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|
| 4 | 0.66 | **0.68** | 0.67 | 0.66 | 0.65 | 0.65 |
| 8 | 0.68 | **0.70** | 0.69 | 0.68 | 0.67 | 0.65 |
| 16 | 0.70 | **0.72** | 0.71 | 0.70 | 0.69 | 0.67 |
| **32** | 0.72 | **0.74** | 0.73 | 0.72 | 0.71 | 0.69 |
| 64 | 0.70 | **0.72** | 0.71 | 0.70 | 0.69 | 0.67 |

**Best configuration: K=32, dim=10 → Pearson r = 0.74**

### Analysis

- Correlation **increases as K grows from 4 to 32** — more components better capture the deviation distribution.
- **Beyond K=32, performance slightly decreases** — likely due to less stable estimation of mixture statistics given the available training data.
- Deviation embedding dimension also matters: **very small dimensions** fail to capture sufficient pronunciation variability; **excessively large dimensions** introduce redundant variation unrelated to pronunciation quality.
- Optimal at **dim=10**, where the trade-off is best balanced.

---

## Key Observations

1. Alignment-free deviation modeling in HuBERT representation space effectively captures pronunciation quality without canonical phoneme boundaries.
2. The i-vector framework suppresses non-pronunciation variability, isolating deviation as the dominant signal.
3. Middle HuBERT layers (Layer 7) provide the optimal representation for pronunciation deviation modeling.
4. The framework is robust under low-resource supervision — competitive even at 300 labeled utterances.
5. Moderate model complexity (K=32 GMM, dim=10 i-vector) is sufficient; larger models do not improve performance.
