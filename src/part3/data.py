"""Eval data for Part 3: `hamishivi/ROCStories`, each row a (prompt,
continuation) pair — `prompt` is a ROCStories story's first sentence,
`continuation` is its remaining four sentences. Every decoding strategy is
given `prompt` and generates its own continuation to compare against this
reference."""

from datasets import Dataset, load_dataset

DATASET_NAME = "hamishivi/ROCStories"


def load_rocstories_eval(
    dataset_name: str = DATASET_NAME,
    split: str = "test",
    n_samples: int = 1000,
    seed: int = 42,
) -> Dataset:
    ds = load_dataset(dataset_name, split=split)
    ds = ds.filter(lambda ex: bool(ex["prompt"].strip()) and bool(ex["continuation"].strip()))
    ds = ds.shuffle(seed=seed)
    n = len(ds) if n_samples is None else min(n_samples, len(ds))
    return ds.select(range(n))
