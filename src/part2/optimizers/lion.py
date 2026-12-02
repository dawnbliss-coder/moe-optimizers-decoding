"""Lion ("Symbolic Discovery of Optimization Algorithms", Chen et al. 2023),
implemented from scratch on top of `torch.optim.Optimizer` directly.

Category: Memory-efficient Optimizers ("Fantastic Pretraining Optimizers
and Where to Find Them", Table 1). AdamW keeps two state buffers per
parameter (`exp_avg`, `exp_avg_sq`); Lion keeps exactly one (`exp_avg`) —
that's literally what makes it memory-efficient, half of AdamW's optimizer
state. It also uses only the *sign* of a momentum-blended gradient as the
update direction, uniform step size per element regardless of gradient
magnitude.

Per-step update (two different momentum coefficients — beta1 for the
update direction, beta2 for the buffer carried to the next step):
    c_t   = beta1 * m_{t-1} + (1 - beta1) * g_t
    x_t   = x_t * (1 - lr * weight_decay) - lr * sign(c_t)
    m_t   = beta2 * m_{t-1} + (1 - beta2) * g_t
"""

import torch
from torch.optim import Optimizer


class Lion(Optimizer):
    def __init__(self, params, lr: float = 1e-4, betas=(0.9, 0.99), weight_decay: float = 0.0):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Lion does not support sparse gradients")

                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]

                if weight_decay != 0.0:
                    p.mul_(1 - lr * weight_decay)

                update_direction = exp_avg.mul(beta1).add(grad, alpha=1 - beta1).sign()
                p.add_(update_direction, alpha=-lr)

                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)

        return loss
