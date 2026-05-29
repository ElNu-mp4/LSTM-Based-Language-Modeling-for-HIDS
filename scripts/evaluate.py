"""
scripts/evaluate.py
-------------------
Evaluate all classifiers on a dataset and produce ROC curve plots.

Usage:
    # Evaluate single models + baselines + ensemble on ADFA-LD
    python scripts/evaluate.py --dataset adfa --ensemble

    # Portability: train on KDD98, evaluate on UNM
    python scripts/evaluate.py --dataset kdd98 --eval_on unm
"""

import os
import sys
import pickle
import argparse
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data.dataset import (
    Vocabulary, load_adfa, load_kdd98, load_unm,
    encode_sequences, prepare_lm_batch,
)
from src.models.lstm_lm import SystemCallLM, _masked_sparse_ce
from src.models.ensemble import EnsembleClassifier, AveragingEnsemble, VotingEnsemble
from src.models.baselines import KNNClassifier, KMeansClassifier
from src.utils.metrics import compute_roc, summarize
from src.utils.visualize import plot_roc_curves


CHECKPOINT_DIRS = {
    "adfa": [
        "checkpoints/adfa_lstm200",
        "checkpoints/adfa_lstm400",
        "checkpoints/adfa_lstm400x2",
    ],
    "kdd98": ["checkpoints/kdd98_lstm200"],
    "unm":   ["checkpoints/unm_lstm200"],
}

MODEL_NAMES = ["LSTM-200", "LSTM-400", "LSTM-400x2"]

TOTAL_STEPS = 0
CURRENT_STEP = 0

def log(msg, symbol="•"):
    print(f"  {symbol} {msg}", flush=True)

def section(title):
    print(f"\n{'-'*55}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'-'*55}", flush=True)

def progress(current, total, label=""):
    bar_len = 30
    filled = int(bar_len * current / total)
    bar = "#" * filled + "." * (bar_len - filled)
    pct = int(100 * current / total)
    print(f"\r  [{bar}] {pct:3d}%  {label}", end="", flush=True)
    if current == total:
        print()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adfa", choices=["adfa", "kdd98", "unm"])
    parser.add_argument("--eval_on", default=None, help="Evaluate portability on a different dataset")
    parser.add_argument("--ensemble", action="store_true", help="Also run ensemble methods")
    parser.add_argument("--baselines", action="store_true", help="Also run kNN and kMC baselines")
    parser.add_argument("--tsne", action="store_true", help="Plot t-SNE embedding visualization")
    parser.add_argument("--save_dir", default="results", help="Directory to save plots")
    return parser.parse_args()


def load_dataset(name: str, cfg_data_dir: str = None):
    dirs = {
        "adfa":  "data/ADFA-LD",
        "kdd98": "data/KDD98",
        "unm":   "data/UNM",
    }
    data_dir = cfg_data_dir or dirs[name]
    if name == "adfa":
        return load_adfa(data_dir)
    elif name == "kdd98":
        return load_kdd98(data_dir)
    elif name == "unm":
        return load_unm(data_dir)


def load_model_from_checkpoint(ckpt_dir: str) -> tuple:
    """Load vocabulary and reconstruct model from checkpoint."""
    from src.models.lstm_lm import SystemCallLM, _masked_sparse_ce
    vocab_path = os.path.join(ckpt_dir, "vocab.pkl")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    model = tf.keras.models.load_model(
        os.path.join(ckpt_dir, "best_model.keras"),
        custom_objects={
            "SystemCallLM": SystemCallLM,
            "_masked_sparse_ce": _masked_sparse_ce
        }
    )
    return model, vocab


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print("\n" + "="*55, flush=True)
    print("  LSTM-HIDS Evaluation Pipeline", flush=True)
    print("="*55, flush=True)

    # -- Load dataset --------------------------------------------------
    section("Step 1/5 — Loading Dataset")
    log(f"Dataset : {args.dataset.upper()}")
    train_seqs_raw, val_seqs_raw, attack_seqs_raw = load_dataset(args.dataset)
    log(f"Train   : {len(train_seqs_raw)} sequences")
    log(f"Val     : {len(val_seqs_raw)} sequences")
    log(f"Attack  : {len(attack_seqs_raw)} sequences")

    if args.eval_on:
        log(f"Portability eval on: {args.eval_on.upper()}")
        _, eval_val_raw, eval_attack_raw = load_dataset(args.eval_on)
        log(f"Eval val    : {len(eval_val_raw)} sequences")
        log(f"Eval attack : {len(eval_attack_raw)} sequences")
    else:
        eval_val_raw    = val_seqs_raw
        eval_attack_raw = attack_seqs_raw

    # -- Load models ---------------------------------------------------
    section("Step 2/5 — Loading Models")
    ckpt_dirs = CHECKPOINT_DIRS.get(args.dataset, [])
    models, vocabs = [], []

    for i, ckpt_dir in enumerate(ckpt_dirs):
        log(f"Loading {MODEL_NAMES[i] if i < len(MODEL_NAMES) else ckpt_dir} ...", ">>")
        if not os.path.exists(ckpt_dir):
            log(f"Checkpoint not found: {ckpt_dir} — skipping", "!!")
            continue
        model, vocab = load_model_from_checkpoint(ckpt_dir)
        models.append(model)
        vocabs.append(vocab)
        log(f"Loaded: {ckpt_dir}", "OK")

    if not models:
        print("\n  No models found. Train first with scripts/train.py")
        return

    log(f"Total models loaded: {len(models)}", "OK")

    vocab = vocabs[0]

    # -- Encode sequences ----------------------------------------------
    section("Step 3/5 — Encoding Sequences")
    log("Encoding training sequences ...")
    train_enc       = encode_sequences(train_seqs_raw, vocab)
    log(f"Done ({len(train_enc)} sequences)", "OK")

    log("Encoding validation sequences ...")
    eval_val_enc    = encode_sequences(eval_val_raw, vocab)
    log(f"Done ({len(eval_val_enc)} sequences)", "OK")

    log("Encoding attack sequences ...")
    eval_attack_enc = encode_sequences(eval_attack_raw, vocab)
    log(f"Done ({len(eval_attack_enc)} sequences)", "OK")

    # -- Individual LSTM models ----------------------------------------
    section("Step 4/5 — Evaluating Individual Models")
    roc_individual: dict = {}

    for i, (model, name) in enumerate(zip(models, MODEL_NAMES[:len(models)])):
        print(f"\n  [{i+1}/{len(models)}] {name}", flush=True)

        log("Computing NLL on validation sequences ...")
        val_scores = model.sequence_nll(eval_val_enc)
        log(f"Done ({len(val_scores)} scores)", "OK")

        log("Computing NLL on attack sequences ...")
        attack_scores = model.sequence_nll(eval_attack_enc)
        log(f"Done ({len(attack_scores)} scores)", "OK")

        fpr, tpr, auc_val = compute_roc(val_scores, attack_scores)
        roc_individual[name] = (fpr, tpr, auc_val)
        summarize(name, fpr, tpr, auc_val)

    # -- Baseline classifiers ------------------------------------------
    if args.baselines:
        print(f"\n  [+] Baseline Classifiers", flush=True)
        primary_model = models[0]

        log("Fitting kNN classifier (k=11) ...")
        knn = KNNClassifier(primary_model, k=11).fit(train_enc)
        log("Scoring kNN on val + attack ...")
        knn_val    = knn.score(eval_val_enc)
        knn_attack = knn.score(eval_attack_enc)
        fpr, tpr, auc_val = compute_roc(knn_val, knn_attack)
        roc_individual["kNN"] = (fpr, tpr, auc_val)
        summarize("kNN", fpr, tpr, auc_val)

        log("Fitting k-Means classifier (k=1) ...")
        kmc = KMeansClassifier(primary_model, k=1).fit(train_enc)
        log("Scoring kMC on val + attack ...")
        kmc_val    = kmc.score(eval_val_enc)
        kmc_attack = kmc.score(eval_attack_enc)
        fpr, tpr, auc_val = compute_roc(kmc_val, kmc_attack)
        roc_individual["kMC"] = (fpr, tpr, auc_val)
        summarize("kMC", fpr, tpr, auc_val)

    log("Plotting individual ROC curves ...")
    plot_roc_curves(
        roc_individual,
        title=f"ROC Curves — {args.dataset.upper()} (Individual Models)",
        save_path=os.path.join(args.save_dir, f"roc_{args.dataset}_individual.png"),
    )
    log(f"Saved: {args.save_dir}/roc_{args.dataset}_individual.png", "OK")

    # -- Ensemble methods ----------------------------------------------
    if args.ensemble and len(models) >= 2:
        section("Step 5/5 — Evaluating Ensemble Methods")
        roc_ensemble: dict = {}

        log("Running Leaky ReLU ensemble (proposed) ...")
        proposed = EnsembleClassifier(models, train_enc)
        val_scores    = proposed.score(eval_val_enc)
        attack_scores = proposed.score(eval_attack_enc)
        fpr, tpr, auc_val = compute_roc(val_scores, attack_scores)
        roc_ensemble["Ensemble-proposed"] = (fpr, tpr, auc_val)
        summarize("Ensemble-proposed", fpr, tpr, auc_val)

        log("Running averaging ensemble ...")
        averaging = AveragingEnsemble(models)
        val_scores    = averaging.score(eval_val_enc)
        attack_scores = averaging.score(eval_attack_enc)
        fpr, tpr, auc_val = compute_roc(val_scores, attack_scores)
        roc_ensemble["Ensemble-averaging"] = (fpr, tpr, auc_val)
        summarize("Ensemble-averaging", fpr, tpr, auc_val)

        log("Running voting ensemble ...")
        voting = VotingEnsemble(models, train_enc)
        val_scores    = voting.score(eval_val_enc)
        attack_scores = voting.score(eval_attack_enc)
        fpr, tpr, auc_val = compute_roc(val_scores, attack_scores)
        roc_ensemble["Ensemble-voting"] = (fpr, tpr, auc_val)
        summarize("Ensemble-voting", fpr, tpr, auc_val)

        log("Plotting ensemble ROC curves ...")
        plot_roc_curves(
            roc_ensemble,
            title=f"ROC Curves — {args.dataset.upper()} (Ensemble Methods)",
            save_path=os.path.join(args.save_dir, f"roc_{args.dataset}_ensemble.png"),
        )
        log(f"Saved: {args.save_dir}/roc_{args.dataset}_ensemble.png", "OK")
    else:
        section("Step 5/5 — Ensemble")
        log("Skipped (use --ensemble flag and ensure 2+ models are loaded)")

    # -- t-SNE visualization -------------------------------------------
    if args.tsne:
        section("Bonus — t-SNE Embedding Visualization")
        from src.utils.visualize import plot_embedding_tsne
        primary_model = models[0]
        log("Extracting embedding matrix ...")
        embed_matrix = primary_model.embedding.get_weights()[0]
        labels = [vocab._idx2token[i] for i in range(embed_matrix.shape[0])]
        log(f"Running t-SNE on {embed_matrix.shape[0]} system call embeddings ...")
        plot_embedding_tsne(
            embed_matrix, labels,
            title="2-D t-SNE of System Call Embeddings",
            save_path=os.path.join(args.save_dir, f"tsne_{args.dataset}.png"),
        )
        log(f"Saved: {args.save_dir}/tsne_{args.dataset}.png", "OK")

    print("\n" + "="*55)
    print(f"  Done! All results saved to: {args.save_dir}/")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()