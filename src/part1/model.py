"""Decoder-only Transformer for Assignment 2, Part 1 (Mixture of Experts).

Attention, normalization, and positional encoding are reused unchanged from
Assignment 1 (src/layers/). Only the FFN sublayer is swappable, between a
dense MLP and the four MoE variants required by the assignment
(src/part1/ffn.py) — everything else here is a plain GPT-style decoder-only
stack: token embedding, causal self-attention blocks, and a tied-free LM
head, matching the `Transformer`/`MoE`/`MLP` shape sketched in the
assignment's appendix.
"""

from typing import Optional

import torch
import torch.nn as nn

from src.layers.attention import GroupedQueryAttention, MultiHeadAttention
from src.layers.norm import LayerNorm, PreNormResidual, RMSNorm
from src.layers.positional import RotaryEmbedding, SinusoidalPositionalEncoding
from src.part1.config import TransformerConfig
from src.part1.ffn import build_ffn

NORM_REGISTRY = {"layernorm": LayerNorm, "rmsnorm": RMSNorm}


def get_causal_mask(seq_len: int, device) -> torch.Tensor:
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    return mask.view(1, 1, seq_len, seq_len)


def get_padding_mask(pad_mask_1d: torch.Tensor) -> torch.Tensor:
    """pad_mask_1d: (batch, seq_len) bool, True = real token, False = pad."""
    return pad_mask_1d[:, None, None, :]


def make_attention(config: TransformerConfig, rotary):
    if config.attention == "mha":
        return MultiHeadAttention(config.d_model, config.n_heads, dropout=config.dropout, rotary=rotary)
    if config.attention == "gqa":
        return GroupedQueryAttention(
            config.d_model, config.n_heads, config.n_kv_heads, dropout=config.dropout, rotary=rotary
        )
    raise ValueError(f"Unknown attention type: {config.attention}")


class DecoderBlock(nn.Module):
    def __init__(self, config: TransformerConfig, rotary):
        super().__init__()
        norm_cls = NORM_REGISTRY[config.norm]
        self.self_attn = make_attention(config, rotary)
        self.ffn = build_ffn(config)
        self.attn_block = PreNormResidual(config.d_model, norm_cls, config.dropout)
        self.ffn_block = PreNormResidual(config.d_model, norm_cls, config.dropout)

    def forward(self, x, mask):
        x = self.attn_block(x, lambda h: self.self_attn(h, h, h, mask=mask))
        x = self.ffn_block(x, self.ffn)
        return x


class DecoderOnlyTransformer(nn.Module):
    """GPT-style decoder-only model. The FFN sublayer of every block is
    whatever `config.ffn_variant` builds (dense MLP, or one of the four MoE
    layouts) via `src/part1/ffn.py::build_ffn`."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        norm_cls = NORM_REGISTRY[config.norm]

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_idx)
        self.embed_scale = config.d_model**0.5
        self.dropout = nn.Dropout(config.dropout)

        self.use_rope = config.pos_encoding == "rope"
        if self.use_rope:
            self.rotary = RotaryEmbedding(config.d_model // config.n_heads, max_len=config.n_ctx)
            self.pos_enc = None
        else:
            self.rotary = None
            self.pos_enc = SinusoidalPositionalEncoding(config.d_model, max_len=config.n_ctx)

        self.blocks = nn.ModuleList([DecoderBlock(config, self.rotary) for _ in range(config.n_layers)])
        self.final_norm = norm_cls(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # tokens: (B, N_ctx) -> logits: (B, N_ctx, vocab_size)
        x = self.token_embed(tokens) * self.embed_scale
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        x = self.dropout(x)

        causal = get_causal_mask(tokens.size(1), tokens.device)
        mask = causal if pad_mask is None else (get_padding_mask(pad_mask) & causal)

        for block in self.blocks:
            x = block(x, mask)

        x = self.final_norm(x)
        return self.lm_head(x)

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_parameters(self) -> int:
        """Total params minus, per block, whichever FFN params sit unused on
        a given forward pass (0 for the dense MLP, the non-routed experts
        for MoE variants)."""
        non_ffn = sum(
            p.numel()
            for name, p in self.named_parameters()
            if ".ffn." not in name
        )
        ffn_active = sum(block.ffn.active_parameters() for block in self.blocks)
        return non_ffn + ffn_active
