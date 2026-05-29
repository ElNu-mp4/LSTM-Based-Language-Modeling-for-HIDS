"""
src/models/baselines.py
-----------------------
kNN and k-Means baseline classifiers (Section 2.3, Kim et al. 2016).

Both use the final LSTM hidden state as a fixed-dimensional
sequence representation, then apply distance-based anomaly scoring.
"""

import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from typing import List
from src.models.lstm_lm import SystemCallLM
from src.data.dataset import prepare_lm_batch


def _get_embeddings(model: SystemCallLM, sequences: List[List[int]], batch_size: int = 64) -> np.ndarray:
    """Extract final LSTM hidden state for each sequence."""
    import numpy as np

    max_len = max(len(s) for s in sequences)
    embeddings = []

    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        X, _ = prepare_lm_batch(batch, model.vocab_size, max_len)
        emb = model.get_embedding(X)          # (B, lstm_units)
        embeddings.append(emb.numpy())

    return np.vstack(embeddings)              # (N, lstm_units)


class KNNClassifier:
    """
    k-Nearest Neighbor anomaly classifier on LSTM embedding space.

    Anomaly score g(x; k) = minimum radius enclosing k nearest training neighbors.
    Higher score → more anomalous.

    Parameters
    ----------
    model    : trained SystemCallLM
    k        : number of neighbors (paper found k=11 optimal for ADFA-LD)
    """

    def __init__(self, model: SystemCallLM, k: int = 11):
        self.model = model
        self.k = k
        self._train_embeddings: np.ndarray = None

    def fit(self, train_sequences: List[List[int]]) -> "KNNClassifier":
        """Index training embeddings."""
        print(f"[kNN] Extracting embeddings for {len(train_sequences)} training sequences...")
        self._train_embeddings = _get_embeddings(self.model, train_sequences)
        print(f"[kNN] Embedding shape: {self._train_embeddings.shape}")
        return self

    def score(self, sequences: List[List[int]]) -> np.ndarray:
        """
        Compute anomaly score for each query sequence.
        Score = Euclidean distance to k-th nearest training neighbor.
        """
        query_embs = _get_embeddings(self.model, sequences)           # (N, D)
        dist_matrix = cdist(query_embs, self._train_embeddings, metric="euclidean")  # (N, M)
        # Sort distances per query, pick k-th nearest
        sorted_dists = np.sort(dist_matrix, axis=1)
        return sorted_dists[:, self.k - 1]


class KMeansClassifier:
    """
    k-Means anomaly classifier on LSTM embedding space.

    Anomaly score h(x; k) = minimum distance to any cluster center.
    Higher score → more anomalous.

    Parameters
    ----------
    model    : trained SystemCallLM
    k        : number of clusters (paper found k=1 optimal for ADFA-LD)
    """

    def __init__(self, model: SystemCallLM, k: int = 1):
        self.model = model
        self.k = k
        self._kmeans: KMeans = None

    def fit(self, train_sequences: List[List[int]]) -> "KMeansClassifier":
        """Cluster training embeddings."""
        print(f"[kMC] Extracting embeddings for {len(train_sequences)} training sequences...")
        train_embs = _get_embeddings(self.model, train_sequences)
        print(f"[kMC] Fitting k-Means with k={self.k}...")
        self._kmeans = KMeans(n_clusters=self.k, random_state=42, n_init=10)
        self._kmeans.fit(train_embs)
        return self

    def score(self, sequences: List[List[int]]) -> np.ndarray:
        """
        Compute anomaly score for each query sequence.
        Score = distance to nearest cluster center.
        """
        query_embs = _get_embeddings(self.model, sequences)           # (N, D)
        centers    = self._kmeans.cluster_centers_                    # (k, D)
        dist_matrix = cdist(query_embs, centers, metric="euclidean") # (N, k)
        return np.min(dist_matrix, axis=1)
