"""Dispatch from a config's `optimizer:` block to a constructed optimizer
instance. Kept separate from train.py so it's reusable (e.g. from a
notebook or a future hyperparameter sweep) without importing the whole
training loop."""

from src.part2.optimizers.adamw import AdamW
from src.part2.optimizers.lion import Lion
from src.part2.optimizers.mars import MARS
from src.part2.optimizers.muon import Muon, build_muon_param_groups


def build_optimizer(model, opt_cfg: dict):
    name = opt_cfg["type"]
    lr = opt_cfg["lr"]
    weight_decay = opt_cfg.get("weight_decay", 0.01)

    if name == "adamw":
        return AdamW(model.parameters(), lr=lr, betas=tuple(opt_cfg.get("betas", (0.9, 0.999))), weight_decay=weight_decay)

    if name == "mars":
        return MARS(
            model.parameters(),
            lr=lr,
            betas=tuple(opt_cfg.get("betas", (0.9, 0.999))),
            weight_decay=weight_decay,
            gamma=opt_cfg.get("gamma", 0.025),
            max_grad_norm=opt_cfg.get("max_grad_norm", 1.0),
        )

    if name == "lion":
        return Lion(model.parameters(), lr=lr, betas=tuple(opt_cfg.get("betas", (0.9, 0.99))), weight_decay=weight_decay)

    if name == "muon":
        groups = build_muon_param_groups(
            model,
            muon_lr=lr,
            momentum=opt_cfg.get("momentum", 0.95),
            muon_weight_decay=weight_decay,
            ns_steps=opt_cfg.get("ns_steps", 5),
            adamw_lr=opt_cfg.get("adamw_lr", lr),
            adamw_betas=tuple(opt_cfg.get("adamw_betas", (0.9, 0.95))),
            adamw_weight_decay=opt_cfg.get("adamw_weight_decay", weight_decay),
        )
        return Muon(groups)

    raise ValueError(f"Unknown optimizer type: {name!r}")
