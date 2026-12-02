"""One-off data prep for Part 1: expand the raw dataset into vi->en / ja->en
pairs, train the shared byte-level BPE tokenizer on them, save the tokenizer
and the (still plain-text) pairs to disk, and report token-count stats used
to plan the "constant training tokens across FFN variants" budget.

Usage:
    uv run python -m src.part1.prepare_data --config configs/part1_data.yaml
"""

import argparse
from pathlib import Path

import yaml

from src.part1.data import load_translation_dataset
from src.part1.tokenizer import TranslationTokenizer
from src.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Part 1 translation data + tokenizer")
    parser.add_argument("--config", type=str, default="configs/part1_data.yaml")
    return parser.parse_args()


def _text_iterator(dataset_dict) -> "list[str]":
    """All source + target strings in the training split, for tokenizer training."""
    train = dataset_dict["train"]
    for text in train["src_text"]:
        yield text
    for text in train["tgt_text"]:
        yield text


def main(config_path: str | None = None) -> None:
    config_path = config_path or "configs/part1_data.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    set_seed(config["seed"])

    print(f"Loading + expanding {config['dataset_name']} ...")
    dataset = load_translation_dataset(
        dataset_name=config["dataset_name"],
        seed=config["seed"],
        max_train_pairs=config["max_train_pairs"],
        min_quality_score=config["min_quality_score"],
        min_labse_score=config["min_labse_score"],
    )
    for split_name, split in dataset.items():
        print(f"  {split_name}: {len(split)} pairs")

    tokenizer_path = Path(config["tokenizer_path"])
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training byte-level BPE tokenizer (vocab_size={config['tokenizer']['vocab_size']}) ...")
    tokenizer = TranslationTokenizer.train(
        _text_iterator(dataset),
        vocab_size=config["tokenizer"]["vocab_size"],
        min_frequency=config["tokenizer"]["min_frequency"],
    )
    tokenizer.save(str(tokenizer_path))
    print(f"  saved tokenizer to {tokenizer_path} (actual vocab size: {tokenizer.vocab_size})")

    pairs_dir = Path(config["pairs_dir"])
    pairs_dir.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(pairs_dir))
    print(f"  saved expanded pairs to {pairs_dir}")

    n_ctx = config["n_ctx"]
    print(f"Tokenizing train split with n_ctx={n_ctx} to report token-budget stats ...")
    train = dataset["train"]
    total_tokens = 0
    truncated = 0
    for row in train:
        example = tokenizer.encode_pair(row["src_lang"], row["src_text"], row["tgt_text"], n_ctx=n_ctx)
        total_tokens += int(example.pad_mask.sum())
        if example.labels[-1] not in (tokenizer.eos_id,) and int(example.pad_mask[-1]):
            truncated += 1  # sequence filled n_ctx without ever emitting <eos>

    print(f"  total non-pad tokens in train split (n_ctx={n_ctx}): {total_tokens:,}")
    print(f"  pairs truncated before <eos> (source+target didn't fit n_ctx): {truncated:,} / {len(train):,}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
