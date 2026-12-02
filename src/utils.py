"""Small helpers shared across parts."""

import random
from pathlib import Path
from typing import Union

import numpy as np
import torch
import yaml

IGNORE_INDEX = -100  # torch.nn.functional.cross_entropy's default ignore_index


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml_config(path: Union[str, Path]) -> dict:
    """Loads a YAML config, following an optional top-level `extends: <path>`
    key (resolved relative to the current file) and deep-merging the child
    config's keys over the parent's. Lets per-variant configs (e.g.
    configs/part1_variant2.yaml) share one base config without repeating it."""
    path = Path(path)
    with open(path) as f:
        config = yaml.safe_load(f) or {}

    extends = config.pop("extends", None)
    if extends:
        base = load_yaml_config(path.parent / extends)
        config = _deep_merge(base, config)

    return config
