"""
src/models/ensemble.py
----------------------
Leaky ReLU ensemble method (Section 2.2, Kim et al. 2016).

Combines m LSTM language models into a single robust classifier
to minimize false alarm rates by accumulating 'highly normal' sequences.

Formula:
    f(x) = Σᵢ wᵢ · LeakyReLU(fᵢ(x) - bᵢ)

where:
    fᵢ(x) = avg negative log-likelihood from model i
    bᵢ    = median of fᵢ values on normal training data
    wᵢ    = 1/m  (uniform weights, no labeled attack data needed)
"""

import numpy as np
from typing import List
from src.models.lstm_lm import SystemCallLM


def leaky_relu(x: np.ndarray, alpha: float = 0.001) -> np.ndarray:
    """Leaky ReLU: max(x, alpha * x). Paper uses alpha=0.001."""
    return np.where(x >= 0, x, alpha * x)


class EnsembleClassifier:
    """
    Leaky ReLU ensemble of multiple LSTM language model classifiers.

    Parameters
    ----------
    models        : list of trained SystemCallLM instances
    bias_sequences: normal training sequences used to compute per-model biases bᵢ
    """

    def __init__(
        self,
        models: List[SystemCallLM],
        bias_sequences: List[List[int]],
        alpha: float = 0.001,
    ):
        self.models = models
        self.alpha  = alpha
        self.m      = len(models)
        self.weights = np.full(self.m, 1.0 / self.m)  # wᵢ = 1/m

        # Compute bᵢ = median of fᵢ(x) on normal training data
        print("Computing ensemble biases on training data...")
        self.biases: List[float] = []
        for i, model in enumerate(models):
            scores = model.sequence_nll(bias_sequences)
            b = float(np.median(scores))
            self.biases.append(b)
            print(f"  Model {i+1}: median NLL (bias) = {b:.4f}")

    def score(self, sequences: List[List[int]]) -> np.ndarray:
        """
        Compute ensemble anomaly score f(x) for each sequence.

        Higher score → more likely anomalous.

        Returns
        -------
        scores : np.ndarray of shape (N,)
        """
        f_values = np.zeros(len(sequences))

        for i, model in enumerate(self.models):
            fi = model.sequence_nll(sequences)           # (N,)
            shifted = fi - self.biases[i]                # fᵢ(x) - bᵢ
            activated = leaky_relu(shifted, self.alpha)  # σ(fᵢ(x) - bᵢ)
            f_values += self.weights[i] * activated      # weighted sum

        return f_values

    def predict(self, sequences: List[List[int]], threshold: float) -> np.ndarray:
        """
        Classify sequences as normal (0) or anomalous (1).

        Parameters
        ----------
        threshold : sequences with score > threshold → anomalous
        """
        scores = self.score(sequences)
        return (scores > threshold).astype(int)


# ─────────────────────────────────────────────
# Averaging and voting ensembles (for comparison)
# ─────────────────────────────────────────────

class AveragingEnsemble:
    """Simple averaging ensemble: f(x) = mean of fᵢ(x) values."""

    def __init__(self, models: List[SystemCallLM]):
        self.models = models

    def score(self, sequences: List[List[int]]) -> np.ndarray:
        scores = np.stack([m.sequence_nll(sequences) for m in self.models], axis=0)
        return np.mean(scores, axis=0)


class VotingEnsemble:
    """
    Majority voting ensemble.
    Each model votes normal/anomalous at its own threshold (median NLL on training).
    """

    def __init__(self, models: List[SystemCallLM], train_sequences: List[List[int]]):
        self.models = models
        self.thresholds = []
        for model in models:
            scores = model.sequence_nll(train_sequences)
            self.thresholds.append(float(np.median(scores)))

    def score(self, sequences: List[List[int]]) -> np.ndarray:
        votes = np.zeros(len(sequences))
        for model, thr in zip(self.models, self.thresholds):
            fi = model.sequence_nll(sequences)
            votes += (fi > thr).astype(float)
        return votes  # higher = more models voted anomalous
