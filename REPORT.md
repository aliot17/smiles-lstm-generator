# Molecule Generation with RNNs — Project Report
**Machine Learning and AI — Campus Wien, SS26**
by Konstantin Zilberburg, Jessica Kirchner
additional resources used: Claude Code by Anthropic

---

## Summary

A character-level LSTM was trained on 1.27 million SMILES strings to model the distribution of drug-like molecules. The model generates new molecules autoregressively, one character at a time, using temperature scaling and top-k sampling. Post-processing filters ensure all submitted molecules are chemically valid and unique.

**Final results:** FCD 0.348 | Validity 1.0 | Uniqueness 1.0 | Novelty 0.962

---

## Preprocessing and SMILES Representation

Molecules are represented as SMILES strings and tokenized at the character level. Each unique character in the training set forms the vocabulary (41 characters total), augmented with three special tokens: `^` (start), `$` (end), and `' '` (padding).

Each SMILES string is encoded as two integer sequences for teacher forcing:
- **Input:** `^ c1 c2 ... cn`
- **Target:** `c1 c2 ... cn $`

Sequences are right-padded to a fixed length of 102 (maximum molecule length 100, plus start and end tokens). The dataset is split 95/5 into training (1,209,208 molecules) and validation (63,643 molecules) with a fixed random seed.

---

## Model Architecture

A two-layer LSTM with an embedding layer and a linear output head:

```
Embedding(41 → 128)
LSTM Layer 1  (hidden=512)
  ↓ dropout=0.2
LSTM Layer 2  (hidden=512)
Linear(512 → 41)
```

```mermaid
flowchart LR
    A["Input
char indices
batch × seq_len"] --> B["Embedding
41 → 128"]
    B --> C["LSTM Layer 1
hidden=512"]
    C --> |dropout=0.2| D["LSTM Layer 2
hidden=512"]
    D --> E["Linear
512 → 41"]
    E --> F["Output
logits
batch × seq × 41"]
```

![MoleculeRNN Architecture](results/model_architecture.png)

At each timestep the model receives one character embedding and outputs logits over the vocabulary, predicting the next character. Total parameters: 3,442,345.

The two stacked LSTM layers allow the model to capture both local SMILES syntax (ring closures, branches) and higher-level molecular structure.

---

## Training Setup and Hyperparameters

| Hyperparameter | Value |
|---|---|
| Batch size | 512 |
| Optimizer | Adam |
| Initial learning rate | 1e-3 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=2) |
| Gradient clipping | norm ≤ 1.0 |
| Early stopping patience | 5 epochs |
| Max epochs | 30 |
| Loss | CrossEntropyLoss (padding ignored) |

Training was performed on Kaggle with a GPU T4 accelerator. The best model checkpoint (lowest validation loss) was saved and used for generation.

---

## Generation and Sampling Strategy

Molecules are generated autoregressively: the model receives one character at a time, carries the LSTM hidden state forward, and samples the next character from the output distribution. Generation starts with the `^` token and stops at `$` or after 102 steps.

512 molecules are generated in parallel per batch for efficiency.

**Temperature scaling** adjusts the sharpness of the sampling distribution:
```
p_i = softmax(logit_i / T)
```

**Top-k sampling** restricts sampling to the k most probable characters at each step, preventing low-probability garbage characters from being selected.

Final parameters: **T = 1.0, top-k = 20**.

---

## Post-processing

Generated SMILES strings are filtered through three steps:
1. **Validity check** via RDKit `MolFromSmiles` — invalid strings are discarded
2. **Canonicalization** via RDKit `MolToSmiles` — ensures consistent representation
3. **Deduplication** — only unique canonical SMILES are kept

Generation continues in batches until 10,000 valid unique molecules are collected.

---

## Evaluation Results

| Metric | Value |
|---|---|
| FCD | 0.348 |
| Validity (filtered) | 1.000 |
| Uniqueness (filtered) | 1.000 |
| Novelty | 0.962 |
| Raw validity (unfiltered) | 0.930 |

FCD was evaluated locally using the `fcd` package against the provided `test_stats.p` reference statistics.

---

## Experiments and Failed Approaches

Several generation parameter combinations were tested:

| Settings | FCD | Novelty |
|---|---|---|
| T=0.9, no top-k | 0.414 | 0.946 |
| T=1.0, no top-k | 0.378 | 0.960 |
| T=0.8, top-k=10 | 0.889 | 0.928 |
| T=1.0, top-k=15 | 0.371 | 0.957 |
| **T=1.0, top-k=20** | **0.348** | **0.962** |

Lower temperature hurt both FCD and novelty — the model became too conservative. Top-k=10 was too aggressive given the small vocabulary of 41 characters, severely reducing diversity. Top-k=20 struck the best balance.

---

## Limitations

- **Character-level validity:** the model can generate structurally invalid SMILES (unmatched brackets, invalid ring closures) since there is no grammar constraint during decoding. Raw validity of 0.930 reflects this — 7% of generated strings are discarded.
- **Model size:** at 3.4M parameters the model is relatively small for a 1.2M molecule dataset. A larger hidden dimension or more layers would likely improve FCD further.
- **Single representation:** SMILES is not a unique molecular representation — the same molecule can be written in many ways. While canonicalization handles deduplication, the model may learn biases from the particular SMILES notation in the training data.

---

See [README.md](README.md) for the repository layout and how to run it.
