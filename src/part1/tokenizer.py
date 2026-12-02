"""A single shared byte-level BPE tokenizer for the vi/ja -> en translation
task.

The source text is not romanized (raw Vietnamese diacritics, raw Japanese
kanji/kana), so a Latin-only or whitespace-based vocabulary would blow up
into near-character-level tokens for Japanese and mishandle Vietnamese
combining marks. Byte-level BPE sidesteps this: it starts from the 256 raw
UTF-8 byte values (so every script is representable with zero OOV) and only
*then* learns merges, giving Vietnamese/Japanese/English a shared vocabulary
without any language-specific preprocessing.

Sequences are laid out as decoder-only LM examples:

    <bos> <src_lang> src_tokens... <sep> <en> tgt_tokens... <eos> <pad>...

with the loss mask (`labels`) set to IGNORE_INDEX everywhere except the
target span (tgt_tokens + <eos>), so training optimizes translation
likelihood rather than source-side language modeling.
"""

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from tokenizers import ByteLevelBPETokenizer, Tokenizer

from src.utils import IGNORE_INDEX

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<sep>", "<vi>", "<ja>", "<en>"]
LANG_TOKENS = {"vi": "<vi>", "ja": "<ja>", "en": "<en>"}

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SEP_TOKEN = "<sep>"


@dataclass
class EncodedExample:
    input_ids: torch.Tensor
    labels: torch.Tensor
    pad_mask: torch.Tensor  # True = real token, False = padding
    src_lang: str


class TranslationTokenizer:
    """Thin wrapper around a `tokenizers` ByteLevelBPE model, specialized for
    the vi/ja -> en decoder-only translation format described above."""

    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer
        self.pad_id = self.token_to_id(PAD_TOKEN)
        self.bos_id = self.token_to_id(BOS_TOKEN)
        self.eos_id = self.token_to_id(EOS_TOKEN)
        self.sep_id = self.token_to_id(SEP_TOKEN)
        self.lang_ids = {lang: self.token_to_id(tok) for lang, tok in LANG_TOKENS.items()}

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16000,
        min_frequency: int = 2,
    ) -> "TranslationTokenizer":
        tok = ByteLevelBPETokenizer()
        tok.train_from_iterator(
            texts,
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
        )
        return cls(tok)

    @classmethod
    def load(cls, path: str) -> "TranslationTokenizer":
        return cls(Tokenizer.from_file(path))

    def save(self, path: str) -> None:
        self._tok.save(path)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def token_to_id(self, token: str) -> int:
        idx = self._tok.token_to_id(token)
        if idx is None:
            raise KeyError(f"Special token {token!r} not found in tokenizer vocab")
        return idx

    def encode_text(self, text: str) -> list:
        return self._tok.encode(text).ids

    def decode(self, ids: list, skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_prompt(self, src_lang: str, src_text: str, max_src_tokens: Optional[int] = None) -> list:
        """Builds just the prompt half of encode_pair's layout
        (<bos> <src_lang> src... <sep> <en>), with no target -- for
        generation, where the target is what the model produces."""
        if src_lang not in self.lang_ids:
            raise ValueError(f"Unknown source language {src_lang!r}")
        src_ids = self.encode_text(src_text)
        if max_src_tokens is not None:
            src_ids = src_ids[:max_src_tokens]
        return [self.bos_id, self.lang_ids[src_lang], *src_ids, self.sep_id, self.lang_ids["en"]]

    def encode_pair(
        self,
        src_lang: str,
        src_text: str,
        tgt_text: str,
        n_ctx: int,
        max_src_tokens: Optional[int] = None,
        max_tgt_tokens: Optional[int] = None,
    ) -> EncodedExample:
        """Builds one training example:
        <bos> <src_lang> src... <sep> <en> tgt... <eos> [<pad> ...]
        truncated/padded to exactly `n_ctx` tokens. Loss is masked (IGNORE_INDEX)
        everywhere except the target span (tgt... <eos>)."""
        if src_lang not in self.lang_ids:
            raise ValueError(f"Unknown source language {src_lang!r}")

        # 4 tokens of fixed overhead: <bos> <src_lang> ... <sep> <en>, plus <eos>.
        overhead = 5
        budget = max(n_ctx - overhead, 0)
        # Reserve at most half the budget for the source by default, so one
        # very long source sentence can't starve the target span it's
        # translating to; an explicit max_src_tokens overrides that split.
        max_src = min(max_src_tokens if max_src_tokens is not None else budget // 2, budget)

        src_ids = self.encode_text(src_text)[:max_src]
        remaining = max(budget - len(src_ids), 0)
        max_tgt = min(max_tgt_tokens, remaining) if max_tgt_tokens is not None else remaining
        tgt_ids = self.encode_text(tgt_text)[:max_tgt]

        prompt = [self.bos_id, self.lang_ids[src_lang], *src_ids, self.sep_id, self.lang_ids["en"]]
        target = [*tgt_ids, self.eos_id]

        input_ids = (prompt + target)[:n_ctx]
        # Shifted by one relative to input_ids: labels[i] must be the token
        # AT i+1 (what the model should predict after seeing input_ids[0..i]
        # under causal attention), not input_ids[i] itself -- position i can
        # already attend to itself, so an unshifted label lets the model
        # "predict" by trivially copying its own current input instead of
        # learning genuine next-token prediction from prior context.
        labels = ([IGNORE_INDEX] * (len(prompt) - 1) + target + [IGNORE_INDEX])[:n_ctx]

        pad_len = n_ctx - len(input_ids)
        pad_mask = [True] * len(input_ids) + [False] * pad_len
        input_ids = input_ids + [self.pad_id] * pad_len
        labels = labels + [IGNORE_INDEX] * pad_len

        return EncodedExample(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            labels=torch.tensor(labels, dtype=torch.long),
            pad_mask=torch.tensor(pad_mask, dtype=torch.bool),
            src_lang=src_lang,
        )
