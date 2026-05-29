# LSTM-Based Host Intrusion Detection System

A TensorFlow/Keras replication of:

> **"LSTM-Based System-Call Language Modeling and Robust Ensemble Method for Designing Host-Based Intrusion Detection Systems"**  
> Kim et al., Seoul National University, 2016 — [arXiv:1611.01726](https://arxiv.org/abs/1611.01726)

---

## Overview

This project treats sequences of OS system calls as a *language*, and trains an LSTM-based language model to learn what "normal" behavior looks like. Anomalous sequences (intrusions) are detected because they produce unexpectedly low probabilities under the learned model.

```
System Call Trace → LSTM Language Model → Avg. Negative Log-Likelihood → Threshold → Normal / Anomalous
```

### Key Components

| Component | Description |
|---|---|
| **LSTM Language Model** | Predicts next system call given history; trained on normal traces only |
| **Thresholding Classifier** | Flags sequences whose avg. negative log-likelihood exceeds threshold θ |
| **Leaky ReLU Ensemble** | Combines multiple LSTM models to reduce false alarm rates |
| **Baseline Classifiers** | kNN and k-Means on LSTM-learned embeddings |

---

## Architecture

```
Input (one-hot, K-dim)
       ↓
Embedding Layer (K → embed_dim)
       ↓
LSTM Layer(s)
       ↓
Output Layer (softmax, K-dim)  →  P(xᵢ | x₁:ᵢ₋₁)
```

Sequence probability:

$$P(x) = \prod_{i=1}^{l} P(x_i \mid x_{1:i-1})$$

Anomaly score (average negative log-likelihood):

$$\text{score}(x) = -\frac{1}{l} \sum_{i=1}^{l} \log P(x_i \mid x_{1:i-1})$$

Ensemble:

$$f(x) = \sum_{i=1}^{m} w_i \cdot \text{LeakyReLU}(f_i(x) - b_i)$$

---

## Datasets

Download from the official sources and place under `data/`:

| Dataset | Source | Notes |
|---|---|---|
| **ADFA-LD** | [UNSW](https://www.unsw.adfa.edu.au/cybersecurity/adfa-ids-datasets/) | Primary benchmark (Ubuntu 11.04) |
| **KDD98** | [MIT Lincoln Lab](https://www.ll.mit.edu/r-d/datasets/1998-darpa-intrusion-detection-evaluation-dataset) | Classic benchmark (Solaris 2.5.1) |
| **UNM** | [UNM](http://www.cs.unm.edu/~immsec/systemcalls.htm) | Used for portability evaluation |

Expected layout:
```
data/
├── ADFA-LD/
│   ├── Training_Data_Master/
│   ├── Validation_Data_Master/
│   └── Attack_Data_Master/
├── KDD98/
└── UNM/
    └── lpr/
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess a dataset
python scripts/preprocess.py --dataset adfa --data_dir data/ADFA-LD

# 3. Train LSTM models (3 configs as in paper)
python scripts/train.py --config configs/adfa_lstm200.yaml
python scripts/train.py --config configs/adfa_lstm400.yaml
python scripts/train.py --config configs/adfa_lstm400x2.yaml

# 4. Evaluate + plot ROC curves
python scripts/evaluate.py --dataset adfa --ensemble
```

---

## Results (Replication)

### ADFA-LD

| Method | AUC | FAR @ 90% DR |
|---|---|---|
| kNN baseline | ~0.85 | ~35% |
| kMC baseline | ~0.85 | ~35% |
| LSTM-200 | ~0.89 | ~25% |
| LSTM-400 | ~0.90 | ~22% |
| LSTM-400×2 | ~0.91 | ~20% |
| **Ensemble (proposed)** | **0.928** | **~16%** |

### Portability (KDD98 → UNM)

| Eval Dataset | Model Trained On | AUC | FAR |
|---|---|---|---|
| KDD98 | KDD98 | 0.994 | 2.3% @ 100% DR |
| UNM | KDD98 (cross-system!) | 0.969 | 5.5% @ 99.8% DR |

---

## Project Structure

```
lstm-hids/
├── configs/              # YAML hyperparameter configs
├── notebooks/            # EDA and visualization notebooks
├── scripts/              # CLI entry points
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── src/
│   ├── data/
│   │   └── dataset.py    # Dataset loaders + preprocessing
│   ├── models/
│   │   ├── lstm_lm.py    # LSTM language model
│   │   ├── ensemble.py   # Leaky ReLU ensemble
│   │   └── baselines.py  # kNN and k-Means classifiers
│   └── utils/
│       ├── metrics.py    # ROC, AUC, FAR computation
│       └── visualize.py  # Plotting + t-SNE embedding viz
├── tests/
├── requirements.txt
└── README.md
```

---

## References

```bibtex
@article{kim2016lstm,
  title={LSTM-based system-call language modeling and robust ensemble method
         for designing host-based intrusion detection systems},
  author={Kim, Gyuwan and Yi, Hayoon and Lee, Jangho and Paek, Yunheung and Yoon, Sungroh},
  journal={arXiv preprint arXiv:1611.01726},
  year={2016}
}
```
