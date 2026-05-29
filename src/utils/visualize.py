"""
src/utils/visualize.py
----------------------
Plotting utilities: ROC curves, t-SNE embedding visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# ROC Curves
# ─────────────────────────────────────────────

def plot_roc_curves(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    title: str = "ROC Curves",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot multiple ROC curves on one figure.

    Parameters
    ----------
    curves : dict mapping label → (fpr, tpr, auc_val)
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    linestyles = ["-", "--", "-.", ":", "-", "--", "-."]
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf"]

    for (label, (fpr, tpr, auc_val)), ls, color in zip(curves.items(), linestyles, colors):
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc_val:.3f})", linestyle=ls, color=color, linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel("False Alarm Rate", fontsize=12)
    ax.set_ylabel("Detection Rate", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# t-SNE Embedding Visualization
# ─────────────────────────────────────────────

def plot_embedding_tsne(
    embeddings: np.ndarray,
    labels: List[str],
    title: str = "2-D Embedding of System Call Representations",
    save_path: Optional[str] = None,
    perplexity: int = 30,
    n_iter: int = 1000,
) -> None:
    """
    Project embeddings to 2-D via t-SNE and plot (Figure 5 in paper).

    Parameters
    ----------
    embeddings : (N, D) array of embedding vectors
    labels     : list of N string labels (system call names)
    """
    from sklearn.manifold import TSNE

    print("Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(coords[:, 0], coords[:, 1], s=10, alpha=0.5, color="#4daf4a")

    for i, label in enumerate(labels):
        ax.annotate(label, (coords[i, 0], coords[i, 1]), fontsize=6, alpha=0.8)

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.grid(alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Training curves
# ─────────────────────────────────────────────

def plot_training_history(
    histories: Dict[str, object],
    metric: str = "loss",
    save_path: Optional[str] = None,
) -> None:
    """Plot training (and validation) loss curves for multiple models."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, history in histories.items():
        ax.plot(history.history[metric], label=f"{label} (train)")
        if f"val_{metric}" in history.history:
            ax.plot(history.history[f"val_{metric}"], linestyle="--", label=f"{label} (val)")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(f"Training {metric.capitalize()}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
