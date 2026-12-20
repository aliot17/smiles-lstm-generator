# Molecule generation with a character-level LSTM

A PyTorch LSTM learns the distribution of drug-like molecules from 1.27 million SMILES strings and samples new ones one character at a time. The final model generates 10,000 valid, unique molecules with a Fréchet ChemNet Distance (FCD) of 0.348 and 96.2% novelty.

Final project for *Machine Learning and AI*, MSc Bioinformatics, FH Campus Wien, summer semester 2026, by Konstantin Zilberburg and Jessica Kirchner.

## Results

| Sampling | FCD (lower is better) | Novelty |
|---|---|---|
| T = 0.8, top-k = 10 | 0.889 | 0.928 |
| T = 0.9, no top-k | 0.414 | 0.946 |
| T = 1.0, no top-k | 0.378 | 0.960 |
| T = 1.0, top-k = 15 | 0.371 | 0.957 |
| **T = 1.0, top-k = 20** | **0.348** | **0.962** |

Raw validity before filtering is 0.93. Lower temperatures and top-k = 10 made the model too conservative and cut diversity; top-k = 20 balanced quality and diversity.

## Method

- **Tokens:** 41 characters plus start (`^`), end (`$`) and padding tokens; sequences padded to 102.
- **Model:** Embedding(128) → 2-layer LSTM (hidden 512, dropout 0.2) → Linear; 3.4 M parameters.
- **Training:** teacher forcing, cross-entropy (padding ignored), Adam (lr 1e-3), ReduceLROnPlateau, gradient clipping at 1.0, early stopping (patience 5), batch 512, 95/5 train/validation split. Trained on a Kaggle T4 GPU.
- **Generation:** batched autoregressive sampling with temperature and top-k, then RDKit validity check, canonicalisation and de-duplication until 10,000 molecules are collected.

Details and limitations: [REPORT.md](REPORT.md).

## Repository

| File | Contents |
|---|---|
| `train.ipynb` | Load data, build the vocabulary, train the LSTM, save the best checkpoint |
| `generate.ipynb` | Load the checkpoint and generate 10,000 molecules |
| `results/best_model.pt` | Trained weights (best validation loss) |
| `results/generated_molecules.txt` | The 10,000 generated SMILES |
| `results/model_architecture.png` | Architecture diagram |

The training set came with the course and is not included. Put it at `data/smiles_train.txt`, then:

```bash
pip install -r requirements.txt
jupyter lab train.ipynb      # writes results/best_model.pt
jupyter lab generate.ipynb   # writes results/submission.txt
```

FCD was computed with the [`fcd`](https://pypi.org/project/fcd/) package against the course's reference statistics.
