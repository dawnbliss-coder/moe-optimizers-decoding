"""One-off data prep for Part 2: load browndw/human-ai-parallel-corpus,
carve train/validation/test splits, tokenize with Part 1's already-trained
byte-level BPE tokenizer (reused as-is), and chunk into dense
(n_ctx + 1)-token blocks for next-token-prediction pretraining.

Usage:
    uv run python -m src.part2.prepare_data --config configs/part2_data.yaml
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from src.part1.tokenizer import TranslationTokenizer
from src.part2.data import load_pretrain_dataset
from src.utils import load_yaml_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Part 2 pretraining data")
    parser.add_argument("--config", type=str, default="configs/part2_data.yaml")
    return parser.parse_args()


def tokenize_and_chunk(tokenizer: TranslationTokenizer, texts, block_size: int) -> np.ndarray:
    """Concatenates all texts (each terminated by <eos>) into one token
    stream and slices it into non-overlapping `block_size`-token blocks
    (block_size = n_ctx + 1, so input = block[:-1], label = block[1:]) —
    dense LM-pretraining chunking with no padding wasted, unlike Part 1's
    per-example format."""
    ids = []
    eos = tokenizer.eos_id
    for text in texts:
        ids.extend(tokenizer.encode_text(text))
        ids.append(eos)
    ids = np.array(ids, dtype=np.int32)
    n_blocks = len(ids) // block_size
    ids = ids[: n_blocks * block_size]
    return ids.reshape(n_blocks, block_size)


def main(config_path: Optional[str] = None) -> None:
    config_path = config_path or "configs/part2_data.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["seed"])

    print(f"Loading + splitting {config['dataset_name']} ...")
    dataset = load_pretrain_dataset(
        dataset_name=config["dataset_name"],
        seed=config["seed"],
        val_fraction=config["val_fraction"],
        test_fraction=config["test_fraction"],
    )
    for name, split in dataset.items():
        print(f"  {name}: {len(split)} docs")

    tokenizer = TranslationTokenizer.load(config["tokenizer_path"])
    print(f"Reusing Part 1 tokenizer (vocab_size={tokenizer.vocab_size}) from {config['tokenizer_path']}")

    n_ctx = config["n_ctx"]
    block_size = n_ctx + 1
    out_dir = Path(config["chunks_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, split in dataset.items():
        blocks = tokenize_and_chunk(tokenizer, split["text"], block_size)
        np.save(out_dir / f"{name}.npy", blocks)
        n_tokens = blocks.shape[0] * n_ctx
        print(f"  {name}: {blocks.shape[0]:,} blocks x {n_ctx} tokens = {n_tokens:,} total tokens -> {out_dir / f'{name}.npy'}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
