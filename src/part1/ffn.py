"""Feed-forward sublayer(s) for the decoder-only transformer (Part 1).

FFN variant 1 (the dense MLP baseline) lives here. The MoE variants
(config.ffn_variant in {2, 3, 4, 5}) live in the sibling `moe.py` and are
wired into `build_ffn` below as each one is implemented.
"""

import torch.nn as nn

from src.part1.config import TransformerConfig


class FFNBase(nn.Module):
    """Common interface: every FFN variant reports how many of its own
    parameters are active on a given forward pass, so Part 1's total/active
    parameter-matching requirement can be checked directly off the model."""

    def active_parameters(self) -> int:
        raise NotImplementedError


class MLP(FFNBase):
    """Variant 1: a standard 2-layer MLP. Always fully active."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
        )

    def forward(self, x):
        return self.net(x)

    def active_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_ffn(config: TransformerConfig) -> FFNBase:
    if config.ffn_variant == 1:
        return MLP(config)
    if config.ffn_variant in (2, 3, 4, 5):
        # Imported lazily to avoid a ffn.py <-> moe.py circular import
        # (moe.py imports FFNBase from this module at load time).
        from src.part1.moe import MoE

        return MoE(config)
    raise ValueError(f"Unknown FFN variant: {config.ffn_variant}")
