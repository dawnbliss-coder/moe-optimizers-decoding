"""Builds a per-language expert-activation heatmap for each MoE FFN variant
(2, 3, 4, 5): for every MoE layer, what fraction of the time each routed
expert is selected when processing Vietnamese-sourced vs Japanese-sourced
input. Uses the router usage every MoE forward pass already records
(`last_expert_indices`, see src/part1/moe.py) -- this is what the
assignment calls "which experts specialized on which language."

Only source-side positions (the prompt region: <bos> <lang> src... <sep>
<en>) are counted, since that's where the input language actually varies;
the target span is always English regardless of source language and
would just dilute the signal.

Produces one heatmap image per variant (side-by-side VI/JA panels) plus
the raw per-(layer, expert, language) frequency table.

Usage:
    uv run python -m src.part1.expert_heatmap --config configs/part1_eval.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from datasets import load_from_disk
from huggingface_hub import hf_hub_download

from src.part1.config import TransformerConfig
from src.part1.model import DecoderOnlyTransformer
from src.part1.moe import MoE
from src.part1.tokenizer import TranslationTokenizer
from src.utils import IGNORE_INDEX, get_device, load_yaml_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build per-language expert-activation heatmaps")
    parser.add_argument("--config", type=str, default="configs/part1_eval.yaml")
    parser.add_argument("--n-examples", type=int, default=200, help="test examples per language to sample")
    parser.add_argument("--out-dir", type=str, default="assets/expert_heatmaps")
    return parser.parse_args()


def load_variant_model(repo_id: str, variant_name: str, device: torch.device):
    path = hf_hub_download(repo_id=repo_id, filename=f"{variant_name}/final.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = DecoderOnlyTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


@torch.no_grad()
def collect_usage(model: DecoderOnlyTransformer, cfg: TransformerConfig, tokenizer: TranslationTokenizer, examples_by_lang: dict, device: torch.device) -> dict:
    """Returns {lang: (n_layers, n_experts) int array} of raw activation
    counts for the routed experts of every MoE block, over source-side
    token positions only."""
    n_experts = None
    for block in model.blocks:
        if isinstance(block.ffn, MoE):
            n_experts = block.ffn.n_experts
            break
    if n_experts is None:
        raise ValueError(f"No MoE blocks found (ffn_variant={cfg.ffn_variant}); dense baseline has no experts")

    counts = {lang: np.zeros((cfg.n_layers, n_experts), dtype=np.int64) for lang in examples_by_lang}

    for lang, rows in examples_by_lang.items():
        for row in rows:
            ex = tokenizer.encode_pair(row["src_lang"], row["src_text"], row["tgt_text"], n_ctx=cfg.n_ctx)
            input_ids = ex.input_ids.unsqueeze(0).to(device)
            pad_mask_t = ex.pad_mask.unsqueeze(0).to(device)
            source_mask = ((ex.labels == IGNORE_INDEX) & ex.pad_mask).to(device)  # (T,)

            model(input_ids, pad_mask=pad_mask_t)  # populates each MoE block's last_expert_indices

            for layer_idx, block in enumerate(model.blocks):
                if not isinstance(block.ffn, MoE):
                    continue
                selected = block.ffn.last_expert_indices[0][source_mask]  # (n_source_tokens, k)
                for e in range(n_experts):
                    counts[lang][layer_idx, e] += int((selected == e).sum().item())

    return counts


def _plot_heatmap(variant: str, freqs: dict, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    langs = list(freqs.keys())
    fig, axes = plt.subplots(1, len(langs), figsize=(5 * len(langs), 4), squeeze=False)
    for ax, lang in zip(axes[0], langs):
        data = freqs[lang]
        im = ax.imshow(data, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"{variant}\n{lang} input")
        ax.set_xlabel("expert")
        ax.set_ylabel("layer")
        ax.set_xticks(range(data.shape[1]))
        ax.set_yticks(range(data.shape[0]))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / f"{variant}_expert_heatmap.png", dpi=150)
    plt.close(fig)


def main(config_path: Optional[str] = None, n_examples: int = 200, out_dir: str = "assets/expert_heatmaps") -> None:
    config_path = config_path or "configs/part1_eval.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["seed"])
    device = get_device()
    print(f"Device: {device}")

    tokenizer = TranslationTokenizer.load(config["tokenizer_path"])
    test = load_from_disk(config["pairs_dir"])["test"].shuffle(seed=config["seed"])

    vi_rows = test.filter(lambda r: r["src_lang"] == "vi").select(range(n_examples))
    ja_rows = test.filter(lambda r: r["src_lang"] == "ja").select(range(n_examples))
    examples_by_lang = {"vi": vi_rows, "ja": ja_rows}
    print(f"Sampled {n_examples} vi + {n_examples} ja test examples")

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    moe_variants = [v for v in config["variants"] if v != "variant1_dense_mlp"]
    all_results = {}

    for variant in moe_variants:
        print(f"\n=== {variant} ===")
        model, cfg = load_variant_model(config["hf_repo_id"], variant, device)
        counts = collect_usage(model, cfg, tokenizer, examples_by_lang, device)

        freqs = {}
        for lang, c in counts.items():
            row_sums = c.sum(axis=1, keepdims=True)
            freqs[lang] = np.divide(c, row_sums, out=np.zeros_like(c, dtype=np.float64), where=row_sums != 0)
            print(f"  {lang} per-layer expert usage:\n{freqs[lang]}")

        all_results[variant] = {lang: freqs[lang].tolist() for lang in freqs}
        _plot_heatmap(variant, freqs, out_dir_path)
        print(f"  saved {out_dir_path / f'{variant}_expert_heatmap.png'}")

    with open(out_dir_path / "expert_usage.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved usage data to {out_dir_path / 'expert_usage.json'}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config, args.n_examples, args.out_dir)
