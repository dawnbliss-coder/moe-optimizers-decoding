"""Config for Part 1's decoder-only transformer, in the style suggested by
the assignment's appendix listing. `ffn_variant` selects which of the 5
required FFN kinds (src/part1/ffn.py) each block uses."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 256
    n_ctx: int = 256
    n_heads: int = 8
    n_kv_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.1
    pad_idx: int = 0
    pos_encoding: str = "rope"  # "sinusoidal" | "rope"
    attention: str = "mha"  # "mha" | "gqa"
    norm: str = "rmsnorm"  # "layernorm" | "rmsnorm"

    # FFN / MoE selection (see problem statement Section 1 deliverable):
    # 1 = dense 2-layer MLP
    # 2 = MoE, 4 experts, 1 active
    # 3 = MoE, 4 experts, 2 active
    # 4 = MoE, 1 always-on shared expert + 3 routed experts, 1 active
    # 5 = MoE, 4 experts, 2 active, active params matched to variant 1
    ffn_variant: int = 1
    n_experts: int = 4
    n_active_experts: int = 1
    n_shared_experts: int = 0
    expert_d_ff: Optional[int] = None  # overrides d_ff for a single expert

    @property
    def use_moe(self) -> bool:
        return self.ffn_variant != 1
