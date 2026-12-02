"""Muon ("Muon is Scalable for LLM Training", Jordan et al./Liu et al. 2025,
arXiv:2502.16982), implemented from scratch on top of `torch.optim.Optimizer`
directly.

Category: Matrix-based Optimizers ("Fantastic Pretraining Optimizers and
Where to Find Them", Table 1). Muon only makes sense for 2D "matrix"
parameters (the hidden-layer weight matrices of attention/FFN blocks): it
takes a Nesterov-momentum gradient estimate and *orthogonalizes* it via a
Newton-Schulz iteration (an iterative polynomial approximation of the
matrix sign function, avoiding an explicit, expensive SVD) before applying
it as the update — every direction in the update ends up with roughly
equal singular value, rather than being dominated by whatever direction
the raw gradient/momentum happened to be biggest in. It's conventionally
paired with an ordinary AdamW update for everything that isn't a hidden
matrix (embeddings, the LM head, and 1D params like norm gains/biases) —
`build_muon_param_groups` below does that split for `DecoderOnlyTransformer`.
"""

import torch
from torch.optim import Optimizer

# Newton-Schulz quintic iteration coefficients (Keller Jordan's Muon), tuned
# so the iteration converges quickly to an orthogonal matrix from a
# Frobenius-normalized start.
_NS_A, _NS_B, _NS_C = 3.4445, -4.7750, 2.0315


def _newton_schulz5(G: torch.Tensor, steps: int) -> torch.Tensor:
    """Approximates msign(G) (the orthogonal polar factor of G) via `steps`
    quintic Newton-Schulz iterations, operating on the smaller of G/G^T so
    the O(n^3) matmuls inside the loop stay on the smaller dimension."""
    assert G.ndim == 2
    X = G / (G.norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = _NS_B * A + _NS_C * (A @ A)
        X = _NS_A * X + B @ X
    if transposed:
        X = X.T
    return X


def build_muon_param_groups(
    model: torch.nn.Module,
    muon_lr: float = 0.02,
    momentum: float = 0.95,
    muon_weight_decay: float = 0.1,
    ns_steps: int = 5,
    adamw_lr: float = 3e-4,
    adamw_betas=(0.9, 0.95),
    adamw_eps: float = 1e-8,
    adamw_weight_decay: float = 0.1,
    excluded_substrings=("token_embed", "lm_head"),
) -> list:
    """Splits a DecoderOnlyTransformer's parameters into a Muon group (2D
    hidden-layer weight matrices) and an AdamW-fallback group (everything
    else: token embedding, LM head, and every 1D param — norm gains,
    biases). Muon deliberately excludes the embedding/LM-head matrices even
    though they're 2D, since they map to/from the vocabulary rather than
    between hidden representations."""
    muon_params, adamw_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not any(s in name for s in excluded_substrings):
            muon_params.append(p)
        else:
            adamw_params.append(p)

    return [
        dict(
            params=muon_params,
            use_muon=True,
            lr=muon_lr,
            momentum=momentum,
            weight_decay=muon_weight_decay,
            ns_steps=ns_steps,
        ),
        dict(
            params=adamw_params,
            use_muon=False,
            lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            weight_decay=adamw_weight_decay,
        ),
    ]


class Muon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
        adamw_betas=(0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            use_muon=True,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon(group)
            else:
                self._step_adamw_fallback(group)

        return loss

    def _step_muon(self, group: dict) -> None:
        lr = group["lr"]
        momentum = group["momentum"]
        weight_decay = group["weight_decay"]
        ns_steps = group["ns_steps"]

        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            assert grad.ndim == 2, "Muon's orthogonalized-momentum path expects 2D (matrix) parameters"

            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            buf = state["momentum_buffer"]

            buf.mul_(momentum).add_(grad)
            # Nesterov-style lookahead: orthogonalize grad + momentum * buf,
            # not just buf itself.
            lookahead = grad.add(buf, alpha=momentum)
            orthogonalized = _newton_schulz5(lookahead, ns_steps)

            if weight_decay != 0.0:
                p.mul_(1 - lr * weight_decay)

            scale = 0.2 * (max(p.size(0), p.size(1)) ** 0.5)
            p.add_(orthogonalized, alpha=-lr * scale)

    def _step_adamw_fallback(self, group: dict) -> None:
        lr = group["lr"]
        beta1, beta2 = group["adamw_betas"]
        eps = group["adamw_eps"]
        weight_decay = group["weight_decay"]

        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)

            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            state["step"] += 1
            step = state["step"]

            if weight_decay != 0.0:
                p.mul_(1 - lr * weight_decay)

            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

            bias_correction1 = 1 - beta1**step
            bias_correction2 = 1 - beta2**step
            denom = (exp_avg_sq.sqrt() / (bias_correction2**0.5)).add_(eps)
            step_size = lr / bias_correction1

            p.addcdiv_(exp_avg, denom, value=-step_size)
