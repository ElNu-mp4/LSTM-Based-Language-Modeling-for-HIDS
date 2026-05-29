"""
scripts/train.py
----------------
Train one LSTM language model from a YAML config.

Usage:
    python scripts/train.py --config configs/adfa_lstm200.yaml
"""

import os
import sys
import yaml
import argparse
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data.dataset import Vocabulary, load_adfa, load_kdd98, load_unm, encode_sequences, prepare_lm_batch
from src.models.lstm_lm import build_model, train
import pickle


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # ── Load dataset ──────────────────────────────────────────────────
    dataset = cfg["dataset"].lower()
    data_dir = cfg["data_dir"]

    if dataset == "adfa":
        train_seqs, val_seqs, attack_seqs = load_adfa(data_dir)
    elif dataset == "kdd98":
        train_seqs, val_seqs, attack_seqs = load_kdd98(data_dir)
    elif dataset == "unm":
        train_seqs, val_seqs, attack_seqs = load_unm(data_dir)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # ── Build vocabulary ───────────────────────────────────────────────
    vocab = Vocabulary()
    vocab.build(train_seqs + val_seqs + attack_seqs)
    print(f"Vocabulary size: {vocab.size}")

    # Encode
    train_enc   = encode_sequences(train_seqs, vocab)
    val_enc     = encode_sequences(val_seqs, vocab)

    # Prepare LM batches
    max_len = max(max(len(s) for s in train_enc), max(len(s) for s in val_enc))
    X_train, Y_train = prepare_lm_batch(train_enc, vocab.size, max_len)
    X_val,   Y_val   = prepare_lm_batch(val_enc,   vocab.size, max_len)

    # ── Build model ────────────────────────────────────────────────────
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    model = build_model(
        vocab_size    = vocab.size,
        embed_dim     = mcfg["embed_dim"],
        lstm_units    = mcfg["lstm_units"],
        num_layers    = mcfg["num_layers"],
        learning_rate = tcfg["learning_rate"],
        clip_norm     = tcfg["clip_norm"],
    )

    # Uniform initialization
    init_range = tcfg.get("init_range", 0.1)
    for var in model.trainable_variables:
        var.assign(tf.random.uniform(var.shape, -init_range, init_range))

    # ── Train ──────────────────────────────────────────────────────────
    save_dir = cfg["output"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(save_dir, "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(os.path.join(save_dir, "training_log.csv")),
    ]

    history = train(
        model,
        X_train, Y_train,
        epochs=tcfg["epochs"],
        batch_size=tcfg["batch_size"],
        validation_data=(X_val, Y_val),
        callbacks=callbacks,
    )

    # ── Save vocabulary and config ─────────────────────────────────────
    with open(os.path.join(save_dir, "vocab.pkl"), "wb") as f:
        pickle.dump(vocab, f)

    print(f"\nModel and vocabulary saved to: {save_dir}")


if __name__ == "__main__":
    main()
