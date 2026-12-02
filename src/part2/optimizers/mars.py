"""MARS ("Unleashing the Power of Variance Reduction for Training Large
Models", Yuan et al. 2024, arXiv:2411.10438) — the MARS-AdamW
instantiation, implemented from scratch on top of `torch.optim.Optimizer`
directly.

Category: Variance-reduced AdamW Variants ("Fantastic Pretraining
Optimizers and Where to Find Them", Table 1). Plain AdamW's moment
estimates are built directly from noisy per-minibatch gradients; MARS
first corrects each gradient with a scaled recursive-momentum term (a
practical, STORM-style variance-reduction estimator using the *previous*
step's raw gradient as a proxy for "the gradient at the old point, on the
new batch") before feeding that corrected estimate through an otherwise-
ordinary AdamW update. Setting `gamma=0` collapses the correction to zero
and MARS reduces exactly to AdamW — this is also how the implementation
below is verified.

Per-step update (x_t the parameter, g_t the raw minibatch gradient):
    c_t   = g_t + gamma * (beta1 / (1 - beta1)) * (g_t - g_{t-1})
    c~_t  = c_t / max(1, ||c_t||_2)          # clipped GLOBALLY across all params
    m_t   = beta1 * m_{t-1} + (1 - beta1) * c~_t
    v_t   = beta2 * v_{t-1} + (1 - beta2) * c~_t^2
    x_t+1 = x_t * (1 - lr * weight_decay) - lr * m_hat_t / (sqrt(v_hat_t) + eps)
"""

import torch
from torch.optim import Optimizer


class MARS(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        gamma: float = 0.025,
        max_grad_norm: float = 1.0,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, gamma=gamma, max_grad_norm=max_grad_norm
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Pass 1: build the variance-reduced correction c_t for every
        # parameter and its global L2 norm across the *entire* model (MARS
        # clips c_t by norm globally, same as torch.nn.utils.clip_grad_norm_).
        corrected = []
        total_sq_norm = 0.0
        for group in self.param_groups:
            beta1, _ = group["betas"]
            correction_scale = group["gamma"] * beta1 / (1 - beta1)
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MARS does not support sparse gradients")

                state = self.state[p]
                prev_grad = state.get("previous_grad")
                c_t = grad if prev_grad is None else grad + correction_scale * (grad - prev_grad)
                state["previous_grad"] = grad.clone()

                corrected.append((group, p, state, c_t))
                total_sq_norm += float(c_t.pow(2).sum())

        total_norm = total_sq_norm**0.5
        max_norm = self.param_groups[0]["max_grad_norm"]
        clip_scale = 1.0 if total_norm <= max_norm else max_norm / (total_norm + 1e-12)

        # Pass 2: standard AdamW update, fed the (clipped) correction c~_t
        # in place of the raw gradient.
        for group, p, state, c_t in corrected:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            c_t = c_t * clip_scale

            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)

            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            state["step"] += 1
            step = state["step"]

            if weight_decay != 0.0:
                p.mul_(1 - lr * weight_decay)

            exp_avg.mul_(beta1).add_(c_t, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(c_t, c_t, value=1 - beta2)

            bias_correction1 = 1 - beta1**step
            bias_correction2 = 1 - beta2**step
            denom = (exp_avg_sq.sqrt() / (bias_correction2**0.5)).add_(eps)
            step_size = lr / bias_correction1

            p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
