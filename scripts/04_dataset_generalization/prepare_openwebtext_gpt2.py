"""
Prepare an OpenWebText GPT-2-tokenized subset for nanoGPT experiments.

The script streams OpenWebText from Hugging Face, encodes with GPT-2 BPE, and
writes uint16 train.bin/val.bin files compatible with train.py.
"""

import argparse
import os
import pickle
from array import array

import tiktoken
from datasets import load_dataset


DATASET_NAME = "Skylion007/openwebtext"
DEFAULT_MAX_TRAIN_TOKENS = 10_000_000
DEFAULT_MAX_VAL_TOKENS = 200_000
DEFAULT_VAL_FRACTION = 0.01
WRITE_CHUNK_TOKENS = 1_000_000


def flush_tokens(path, tokens):
    with open(path, "ab") as f:
        array("H", tokens).tofile(f)
    tokens.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train-tokens", type=int, default=DEFAULT_MAX_TRAIN_TOKENS)
    parser.add_argument("--max-val-tokens", type=int, default=DEFAULT_MAX_VAL_TOKENS)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument(
        "--output-dir",
        default="backends/nanogpt/data/openwebtext_gpt2_50m",
        help="directory to write train.bin, val.bin, and meta.pkl",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing output directory with train.bin or val.bin",
    )
    args = parser.parse_args()

    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be in (0, 1)")

    here = os.path.dirname(__file__)
    output_dir = os.path.abspath(args.output_dir or here)
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.bin")
    val_path = os.path.join(output_dir, "val.bin")
    meta_path = os.path.join(output_dir, "meta.pkl")

    for path in (train_path, val_path):
        if os.path.exists(path):
            if not args.force:
                raise FileExistsError(f"{path} already exists; pass --force to overwrite")
            os.remove(path)

    enc = tiktoken.get_encoding("gpt2")
    eos = enc.eot_token
    dataset = load_dataset(DATASET_NAME, split="train", streaming=True)
    val_stride = max(1, int(round(1.0 / args.val_fraction)))

    train_buffer = []
    val_buffer = []
    train_count = 0
    val_count = 0

    for i, row in enumerate(dataset):
        text = row.get("text", "")
        if not text:
            continue

        tokens = enc.encode_ordinary(text)
        tokens.append(eos)
        if not tokens:
            continue

        use_val = (i % val_stride) == 0
        if use_val and val_count < args.max_val_tokens:
            keep = min(len(tokens), args.max_val_tokens - val_count)
            val_buffer.extend(tokens[:keep])
            val_count += keep
            if len(val_buffer) >= WRITE_CHUNK_TOKENS:
                flush_tokens(val_path, val_buffer)
        elif train_count < args.max_train_tokens:
            keep = min(len(tokens), args.max_train_tokens - train_count)
            train_buffer.extend(tokens[:keep])
            train_count += keep
            if len(train_buffer) >= WRITE_CHUNK_TOKENS:
                flush_tokens(train_path, train_buffer)

        if train_count >= args.max_train_tokens and val_count >= args.max_val_tokens:
            break

    if train_buffer:
        flush_tokens(train_path, train_buffer)
    if val_buffer:
        flush_tokens(val_path, val_buffer)

    meta = {
        "vocab_size": enc.n_vocab,
        "tokenizer": "gpt2",
        "dataset": DATASET_NAME,
        "train_tokens": train_count,
        "val_tokens": val_count,
        "val_fraction": args.val_fraction,
        "output_dir": output_dir,
    }
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)

    print(f"dataset: {DATASET_NAME}")
    print("tokenizer: gpt2")
    print(f"vocab size: {enc.n_vocab:,}")
    print(f"output dir: {output_dir}")
    print(f"train has {train_count:,} tokens")
    print(f"val has {val_count:,} tokens")


if __name__ == "__main__":
    main()
