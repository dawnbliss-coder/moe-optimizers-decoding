"""Data prep for Part 1's translation task.

Loads `belumind/en-vi-ja-curated-500k-triplets` (predefined train / validation
/ test splits, columns: en, vi, ja, quality_score, labse_score, source) and
turns each row into two decoder-only training pairs — (vi -> en) and
(ja -> en) — as required by the assignment. Text is left exactly as given
(non-romanized Vietnamese/Japanese), which is why the tokenizer in
`tokenizer.py` has to be trained on it directly rather than assuming a
Latin-only vocabulary.
"""

from typing import Optional

from datasets import Dataset, DatasetDict, load_dataset

DATASET_NAME = "belumind/en-vi-ja-curated-500k-triplets"
SOURCE_LANGS = ("vi", "ja")
TARGET_LANG = "en"


def _expand_to_pairs(batch: dict) -> dict:
    """One dataset row -> two rows: {src_lang: 'vi', src_text, tgt_text} and
    {src_lang: 'ja', src_text, tgt_text}, both targeting the same English text."""
    src_lang, src_text, tgt_text = [], [], []
    for vi, ja, en in zip(batch["vi"], batch["ja"], batch["en"]):
        src_lang.append("vi")
        src_text.append(vi)
        tgt_text.append(en)
        src_lang.append("ja")
        src_text.append(ja)
        tgt_text.append(en)
    return {"src_lang": src_lang, "src_text": src_text, "tgt_text": tgt_text}


def make_language_pairs(
    split: Dataset,
    min_quality_score: Optional[float] = None,
    min_labse_score: Optional[float] = None,
) -> Dataset:
    if min_quality_score is not None:
        split = split.filter(lambda ex: ex["quality_score"] >= min_quality_score)
    if min_labse_score is not None:
        split = split.filter(lambda ex: ex["labse_score"] >= min_labse_score)

    split = split.filter(
        lambda ex: bool(ex["vi"].strip()) and bool(ex["ja"].strip()) and bool(ex["en"].strip())
    )

    return split.map(
        _expand_to_pairs,
        batched=True,
        remove_columns=split.column_names,
        desc="expanding vi/ja rows into (src_lang, src_text, tgt_text) pairs",
    )


def load_translation_dataset(
    dataset_name: str = DATASET_NAME,
    seed: int = 42,
    max_train_pairs: Optional[int] = None,
    min_quality_score: Optional[float] = None,
    min_labse_score: Optional[float] = None,
) -> DatasetDict:
    """Returns a DatasetDict with 'train' / 'validation' / 'test' splits, each
    holding {src_lang, src_text, tgt_text} rows (2 per source row: vi->en,
    ja->en). `max_train_pairs` subsamples the (already expanded) training
    split for quick local debugging runs; validation/test are left untouched
    since they're small (~24.8k rows / ~49.6k pairs) and used for final metrics."""
    raw = load_dataset(dataset_name)

    splits = {}
    for name in ("train", "validation", "test"):
        pairs = make_language_pairs(raw[name], min_quality_score, min_labse_score)
        if name == "train" and max_train_pairs is not None and max_train_pairs < len(pairs):
            pairs = pairs.shuffle(seed=seed).select(range(max_train_pairs))
        splits[name] = pairs

    return DatasetDict(splits)
