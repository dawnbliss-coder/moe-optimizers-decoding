"""torch Dataset/collate glue between the raw {src_lang, src_text, tgt_text}
HF Dataset rows (src/part1/data.py) and the fixed-length tensors the decoder-
only transformer expects. Tokenization happens lazily per-item, so changing
`n_ctx` or swapping in a different trained tokenizer doesn't require
re-running data prep."""

import torch
from torch.utils.data import Dataset

from src.part1.tokenizer import TranslationTokenizer


class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer: TranslationTokenizer, n_ctx: int):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.n_ctx = n_ctx

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        row = self.pairs[idx]
        example = self.tokenizer.encode_pair(
            row["src_lang"], row["src_text"], row["tgt_text"], n_ctx=self.n_ctx
        )
        return {
            "input_ids": example.input_ids,
            "labels": example.labels,
            "pad_mask": example.pad_mask,
            "src_lang": example.src_lang,
        }


def collate(batch: list) -> dict:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "pad_mask": torch.stack([b["pad_mask"] for b in batch]),
        "src_lang": [b["src_lang"] for b in batch],
    }
