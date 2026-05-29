"""
src/models/lstm_lm.py
---------------------
LSTM-based system-call language model.

Architecture (Figure 2 in Kim et al. 2016):
    Input (one-hot, K-dim)
        → Embedding (K → embed_dim)
        → LSTM layer(s)
        → Dense + Softmax (K-dim)
        → P(xᵢ | x₁:ᵢ₋₁)

Anomaly score = average negative log-likelihood of the sequence.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import List, Optional, Tuple


class SystemCallLM(keras.Model):
    """
    LSTM Language Model for system-call sequences.

    Parameters
    ----------
    vocab_size   : K — total number of distinct system calls + special tokens
    embed_dim    : dimension of the call embedding space
    lstm_units   : number of LSTM cells per layer
    num_layers   : number of stacked LSTM layers (1 or 2 as in the paper)
    dropout_rate : dropout probability (paper uses 0.5)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        lstm_units: int,
        num_layers: int = 1,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.vocab_size   = vocab_size
        self.embed_dim    = embed_dim
        self.lstm_units   = lstm_units
        self.num_layers   = num_layers
        self.dropout_rate = dropout_rate

        # Embedding matrix W (paper: embed_dim == lstm_units)
        self.embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim,
            name="embedding",
        )

        # Stacked LSTM layers
        self.lstm_layers = [
            layers.LSTM(
                units=lstm_units,
                return_sequences=True,
                return_state=True,
                name=f"lstm_{i}",
            )
            for i in range(num_layers)
        ]

        self.dropout = layers.Dropout(dropout_rate)

        # Output projection: hidden → vocab softmax
        self.output_projection = layers.Dense(vocab_size, name="output_projection")

    def get_config(self):
        config = super().get_config()
        config.update({
            "vocab_size":    self.vocab_size,
            "embed_dim":     self.embed_dim,
            "lstm_units":    self.lstm_units,
            "num_layers":    self.num_layers,
            "dropout_rate":  self.dropout_rate,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
    
    def call(self, x, training: bool = False) -> tf.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x        : int tensor of shape (batch, seq_len)  — input call indices
        training : bool — enables dropout during training

        Returns
        -------
        logits   : float tensor of shape (batch, seq_len, vocab_size)
        """
        # (batch, seq_len) → (batch, seq_len, embed_dim)
        h = self.embedding(x)
        h = self.dropout(h, training=training)

        for lstm in self.lstm_layers:
            h, _, _ = lstm(h)
            h = self.dropout(h, training=training)

        # (batch, seq_len, vocab_size)
        logits = self.output_projection(h)
        return logits

    def get_embedding(self, x) -> tf.Tensor:
        """
        Extract the final LSTM hidden state as a sequence representation.
        Used by kNN and k-Means baseline classifiers.

        Returns
        -------
        state : float tensor of shape (batch, lstm_units)
        """
        h = self.embedding(x)
        for lstm in self.lstm_layers:
            h, last_h, _ = lstm(h)
        return last_h  # final hidden state

    def sequence_nll(self, sequences: List[List[int]], batch_size: int = 64) -> np.ndarray:
        """
        Compute average negative log-likelihood for each sequence.

        This is the anomaly score: higher = more anomalous.

        Parameters
        ----------
        sequences : list of integer-encoded sequences
        batch_size : inference batch size

        Returns
        -------
        scores : np.ndarray of shape (N,)
        """
        from src.data.dataset import Vocabulary, prepare_lm_batch

        scores = []
        max_len = max(len(s) for s in sequences)

        for start in range(0, len(sequences), batch_size):
            batch_seqs = sequences[start : start + batch_size]
            X, Y = prepare_lm_batch(batch_seqs, self.vocab_size, max_len)

            logits = self(X, training=False)  # (B, T, V)
            log_probs = tf.nn.log_softmax(logits, axis=-1)  # (B, T, V)

            # Gather log-prob of the actual next call at each step
            B, T = Y.shape
            indices = tf.cast(Y, tf.int32)
            # (B, T)
            gathered = tf.gather(log_probs, indices, batch_dims=2)

            # Mask padding (Y == 0)
            mask = tf.cast(Y != 0, tf.float32)
            lengths = tf.reduce_sum(mask, axis=1)  # (B,)

            # Average NLL per sequence
            nll_per_seq = -tf.reduce_sum(gathered * mask, axis=1) / tf.maximum(lengths, 1.0)
            scores.extend(nll_per_seq.numpy().tolist())

        return np.array(scores)


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

def build_model(
    vocab_size: int,
    embed_dim: int,
    lstm_units: int,
    num_layers: int = 1,
    learning_rate: float = 1e-4,
    clip_norm: float = 5.0,
) -> SystemCallLM:
    """
    Instantiate and compile the LSTM language model.

    Optimizer: Adam with gradient clipping (paper: lr=0.0001, clip_norm=5).
    Loss: sparse categorical cross-entropy (= maximizing log-likelihood).
    """
    model = SystemCallLM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        lstm_units=lstm_units,
        num_layers=num_layers,
    )

    optimizer = keras.optimizers.Adam(
        learning_rate=learning_rate,
        clipnorm=clip_norm,
    )

    model.compile(
        optimizer=optimizer,
        loss=_masked_sparse_ce,
    )

    return model


def _masked_sparse_ce(y_true, y_pred):
    """
    Sparse cross-entropy loss that ignores padding tokens (index 0).
    """
    mask = tf.cast(y_true != 0, tf.float32)
    loss = keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=True)
    loss = loss * mask
    return tf.reduce_sum(loss) / tf.maximum(tf.reduce_sum(mask), 1.0)


def train(
    model: SystemCallLM,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    validation_data: Optional[Tuple] = None,
    callbacks: Optional[list] = None,
) -> keras.callbacks.History:
    """Train the language model."""
    return model.fit(
        X_train,
        Y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        callbacks=callbacks or [],
        verbose=1,
    )