"""torch Dataset for Part 2's next-token-prediction pretraining.

Unlike Part 1's per-example (prompt, target) translation format — which
needs padding and a loss mask because prompt/target lengths vary — Part 2
is plain LM pretraining over dense, non-overlapping (n_ctx + 1)-token
blocks (see prepare_data.py::tokenize_and_chunk): every position has a
valid next-token target, so no padding or IGNORE_INDEX masking is needed.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class LMBlockDataset(Dataset):
    def __init__(self, blocks: np.ndarray):
        # blocks: (num_blocks, n_ctx + 1) int array; input = block[:-1], label = block[1:]
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict:
        block = torch.from_numpy(self.blocks[idx].astype(np.int64))
        return {"input_ids": block[:-1], "labels": block[1:]}


def collate(batch: list) -> dict:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }
