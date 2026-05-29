"""
scripts/preprocess.py
---------------------
Validate dataset structure and print dataset statistics.

Usage:
    python scripts/preprocess.py --dataset adfa --data_dir data/ADFA-LD
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data.dataset import load_adfa, load_kdd98, load_unm, Vocabulary, encode_sequences


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["adfa", "kdd98", "unm"])
    parser.add_argument("--data_dir", required=True)
    return parser.parse_args()


def print_stats(name: str, sequences):
    lengths = [len(s) for s in sequences]
    if not lengths:
        print(f"  {name}: 0 sequences")
        return
    print(f"  {name}: {len(sequences)} sequences | "
          f"len min={min(lengths)} mean={np.mean(lengths):.1f} max={max(lengths)}")


def main():
    args = parse_args()

    if args.dataset == "adfa":
        train, val, attacks = load_adfa(args.data_dir)
    elif args.dataset == "kdd98":
        train, val, attacks = load_kdd98(args.data_dir)
    elif args.dataset == "unm":
        train, val, attacks = load_unm(args.data_dir)

    print("\n=== Dataset Statistics ===")
    print_stats("Train (normal)", train)
    print_stats("Val   (normal)", val)
    print_stats("Attack",         attacks)

    all_seqs = train + val + attacks
    vocab = Vocabulary()
    vocab.build(all_seqs)
    print(f"\nVocabulary size: {vocab.size} unique system calls")

    # Show most common calls
    from collections import Counter
    counter = Counter(tok for seq in all_seqs for tok in seq)
    print("\nTop 10 system calls:")
    for call, count in counter.most_common(10):
        print(f"  {call:20s}  {count:6d}")


if __name__ == "__main__":
    main()
