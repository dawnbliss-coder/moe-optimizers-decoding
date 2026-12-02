"""Data loading for Part 2's next-token-prediction pretraining corpus.

`browndw/human-ai-parallel-corpus` ships as a single 'train' split merging
human-written text with several LLMs' completions (columns: doc_id, text),
with no source label and no train/validation/test split. Plain LM
pretraining doesn't need to know who wrote a given chunk, so every row is
used as-is; we carve our own train/validation/test split since the dataset
doesn't provide one.
"""

from datasets import DatasetDict, load_dataset

DATASET_NAME = "browndw/human-ai-parallel-corpus"


def load_pretrain_dataset(
    dataset_name: str = DATASET_NAME,
    seed: int = 42,
    val_fraction: float = 0.02,
    test_fraction: float = 0.02,
) -> DatasetDict:
    raw = load_dataset(dataset_name, split="train")
    raw = raw.filter(lambda ex: bool(ex["text"].strip()))
    raw = raw.shuffle(seed=seed)

    n = len(raw)
    n_test = int(n * test_fraction)
    n_val = int(n * val_fraction)

    test = raw.select(range(n_test))
    validation = raw.select(range(n_test, n_test + n_val))
    train = raw.select(range(n_test + n_val, n))

    return DatasetDict({"train": train, "validation": validation, "test": test})
