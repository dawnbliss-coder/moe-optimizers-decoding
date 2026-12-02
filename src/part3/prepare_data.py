"""One-off data prep for Part 3: subsample hamishivi/ROCStories' test split
to an eval set (>= 1000 samples per the assignment), save it to disk, and
report prompt/continuation token-length stats (using Pythia's own
tokenizer) to inform later `max_new_tokens` choices for decoding.

Usage:
    uv run python -m src.part3.prepare_data --config configs/part3_data.yaml
"""

import argparse
from pathlib import Path
from typing import Optional

from transformers import AutoTokenizer

from src.part3.data import load_rocstories_eval
from src.utils import load_yaml_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Part 3 ROCStories eval set")
    parser.add_argument("--config", type=str, default="configs/part3_data.yaml")
    return parser.parse_args()


def main(config_path: Optional[str] = None) -> None:
    config_path = config_path or "configs/part3_data.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["seed"])

    print(f"Loading + subsampling {config['dataset_name']} ({config['split']} split) ...")
    eval_set = load_rocstories_eval(
        dataset_name=config["dataset_name"],
        split=config["split"],
        n_samples=config["n_samples"],
        seed=config["seed"],
    )
    print(f"  eval set size: {len(eval_set)} (assignment minimum: 1000)")
    assert len(eval_set) >= 1000, "Assignment requires a minimum of 1000 eval samples"

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    prompt_lens = [len(ids) for ids in tokenizer(list(eval_set["prompt"]))["input_ids"]]
    cont_lens = [len(ids) for ids in tokenizer(list(eval_set["continuation"]))["input_ids"]]
    print(f"  prompt tokens: min={min(prompt_lens)} max={max(prompt_lens)} avg={sum(prompt_lens) / len(prompt_lens):.1f}")
    print(f"  continuation tokens: min={min(cont_lens)} max={max(cont_lens)} avg={sum(cont_lens) / len(cont_lens):.1f}")

    eval_dir = Path(config["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_set.save_to_disk(str(eval_dir))
    print(f"  saved eval set to {eval_dir}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
