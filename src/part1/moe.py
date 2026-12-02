"""MoE FFN variants (2-5) for Part 1.

One `MoE` class covers all four MoE layouts the assignment asks for —
variant 2 (4 experts, top-1), variant 3 (4 experts, top-2), variant 4
(1 always-on shared expert + 3 routed, top-1 of those), and variant 5
(4 experts, top-2, same shape as variant 3) all differ only in
`TransformerConfig.n_experts` / `n_active_experts` / `n_shared_experts`.
Variants 2-4 size each expert so *total* params match the dense baseline;
variant 5 instead sizes each expert so *active* params match the dense
baseline (see `solve_expert_d_ff`'s `n_matched_experts` argument) — total
params end up larger than the baseline for variant 5, which is the point
of that ablation.

Routing follows the standard (Mixtral-style) top-k softmax gate: a linear
router scores all experts, softmax normalizes those scores, the top-k are
kept and renormalized to sum to 1, and each selected expert's output is
scaled by its renormalized weight before summing. Every expert forward is
computed for the full batch and masked by its (possibly zero) weight —
this is mathematically identical to a sparse gather/dispatch (masked-out
tokens get exactly zero gradient into that expert) but simpler to read;
at this assignment's model/sequence scale (n_experts=4) the wasted FLOPs
are negligible.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.part1.config import TransformerConfig
from src.part1.ffn import FFNBase


class Expert(nn.Module):
    """One dense 2-layer MLP expert — same shape as ffn.py's MLP, but with
    its own (typically smaller) hidden dim so N of them can be swapped in
    for one dense FFN at an equal total parameter budget."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def dense_mlp_parameters(d_model: int, d_ff: int) -> int:
    """Parameter count of the variant-1 dense 2-layer MLP baseline
    (src/part1/ffn.py::MLP), used as the total-parameter target for
    variants 2-4."""
    return 2 * d_model * d_ff + d_ff + d_model


def router_parameters(d_model: int, n_routed_experts: int) -> int:
    return d_model * n_routed_experts + n_routed_experts


def solve_expert_d_ff(d_model: int, n_matched_experts: int, target_params: int, router_params: int) -> int:
    """Picks a per-expert hidden dim so that `n_matched_experts` identically-
    sized dense experts plus a linear router over the routed subset have
    (as close as an integer d_ff allows) exactly `target_params` parameters.

    Passing all experts (routed + shared) as `n_matched_experts` matches
    *total* params to `target_params` (variants 2-4); passing only
    `n_active_experts` instead matches *active* params (variant 5) — the
    algebra is identical, only which expert count is being solved for
    differs."""
    numerator = target_params - router_params - n_matched_experts * d_model
    denominator = n_matched_experts * (2 * d_model + 1)
    d_ff = round(numerator / denominator)
    return max(d_ff, 1)


class MoE(FFNBase):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.n_experts = config.n_experts
        self.n_active_experts = config.n_active_experts
        self.n_shared_experts = config.n_shared_experts
        assert 1 <= self.n_active_experts <= self.n_experts

        if config.expert_d_ff is not None:
            d_ff = config.expert_d_ff
        elif config.ffn_variant == 5:
            # Variant 5: size experts so ACTIVE params match the dense
            # baseline (total params end up larger — that's the ablation).
            target_active = dense_mlp_parameters(config.d_model, config.d_ff)
            d_ff = solve_expert_d_ff(
                d_model=config.d_model,
                n_matched_experts=self.n_active_experts,
                target_params=target_active,
                router_params=router_parameters(config.d_model, self.n_experts),
            )
        else:
            target_total = dense_mlp_parameters(config.d_model, config.d_ff)
            d_ff = solve_expert_d_ff(
                d_model=config.d_model,
                n_matched_experts=self.n_experts + self.n_shared_experts,
                target_params=target_total,
                router_params=router_parameters(config.d_model, self.n_experts),
            )

        self.router = nn.Linear(config.d_model, self.n_experts)
        self.experts = nn.ModuleList(
            [Expert(config.d_model, d_ff, config.dropout) for _ in range(self.n_experts)]
        )
        self.shared_experts = (
            nn.ModuleList([Expert(config.d_model, d_ff, config.dropout) for _ in range(self.n_shared_experts)])
            if self.n_shared_experts > 0
            else None
        )

        # Instrumentation for the expert-usage / language-specialization
        # heatmap deliverable: populated fresh on every forward() call.
        self.last_expert_indices = None  # (B, T, n_active_experts) long
        self.last_router_probs = None  # (B, T, n_experts) float

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        logits = self.router(x)  # (B, T, n_experts)
        probs = F.softmax(logits, dim=-1)
        top_probs, top_idx = probs.topk(self.n_active_experts, dim=-1)  # (B, T, k)
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)

        self.last_expert_indices = top_idx.detach()
        self.last_router_probs = probs.detach()

        out = x.new_zeros(b, t, d)
        for e, expert in enumerate(self.experts):
            slot_mask = top_idx == e  # (B, T, k)
            if not bool(slot_mask.any()):
                continue
            weight = (top_probs * slot_mask).sum(dim=-1, keepdim=True)  # (B, T, 1)
            out = out + expert(x) * weight

        if self.shared_experts is not None:
            for shared in self.shared_experts:
                out = out + shared(x)

        return out

    def active_parameters(self) -> int:
        router_params = sum(p.numel() for p in self.router.parameters())
        expert_params = self.experts[0].num_parameters()
        shared_params = self.n_shared_experts * self.shared_experts[0].num_parameters() if self.shared_experts else 0
        return router_params + self.n_active_experts * expert_params + shared_params
