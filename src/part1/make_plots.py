"""Builds the two Part 1 summary plots from the real experimental results
(test-set perplexity/BLEU, and per-layer expert usage) already collected
via src/part1/evaluate.py and src/part1/expert_heatmap.py.

Usage:
    uv run python -m src.part1.make_plots
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Real results from src/part1/evaluate.py (assets/part1_test_results.json),
# 1000-pair test-set run.
TEST_RESULTS = {
    "1. Dense": {"perplexity": 263.53, "bleu": 1.37},
    "2. MoE top-1": {"perplexity": 279.58, "bleu": 1.28},
    "3. MoE top-2": {"perplexity": 272.40, "bleu": 1.19},
    "4. Shared+routed": {"perplexity": 265.76, "bleu": 0.90},
    "5. Active-matched": {"perplexity": 257.94, "bleu": 1.16},
}

# Real per-layer expert usage from src/part1/expert_heatmap.py
# (assets/expert_heatmaps/expert_usage.json), Japanese-input rows (chosen
# because it's the one language with complete data for all 4 MoE variants;
# Vietnamese rows are nearly identical wherever both are available -- see
# the heatmap PNGs and part1_analysis.md for that comparison).
EXPERT_USAGE_JA = {
    "2. MoE top-1": [
        [0.261, 0.224, 0.230, 0.286],
        [0.176, 0.182, 0.252, 0.390],
        [0.406, 0.177, 0.138, 0.279],
        [0.012, 0.296, 0.466, 0.226],
        [0.470, 0.387, 0.039, 0.104],
        [0.713, 0.027, 0.207, 0.053],
    ],
    "3. MoE top-2": [
        [0.24337212, 0.18052642, 0.31403776, 0.2620637],
        [0.2554835, 0.15096319, 0.28027847, 0.31327484],
        [0.37983979, 0.06809079, 0.31403776, 0.23803166],
        [0.0787717, 0.3520885, 0.15744803, 0.41169178],
        [0.45899294, 0.03461759, 0.03576197, 0.4706275],
        [0.19406828, 0.28695403, 0.04644288, 0.47253481],
    ],
    "4. Shared+routed": [
        [0.349609, 0.30917414, 0.34121686],
        [0.40549304, 0.31413313, 0.28037383],
        [0.31031852, 0.36276941, 0.32691207],
        [0.29429716, 0.19282853, 0.51287431],
        [0.47377456, 0.22735075, 0.29887469],
        [0.06103376, 0.57829487, 0.36067137],
    ],
    "5. Active-matched": [
        [0.21428571, 0.20179287, 0.28876597, 0.29515545],
        [0.2398436, 0.16526798, 0.28752623, 0.3073622],
        [0.25452985, 0.14810223, 0.38012588, 0.21724204],
        [0.00753385, 0.38870875, 0.15744803, 0.44630936],
        [0.15372878, 0.06151059, 0.46643143, 0.3183292],
        [0.01659355, 0.03194736, 0.47415602, 0.47730307],
    ],
}


def plot_variant_comparison(out_path: Path) -> None:
    names = list(TEST_RESULTS.keys())
    ppl = [TEST_RESULTS[n]["perplexity"] for n in names]
    bleu = [TEST_RESULTS[n]["bleu"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(names)))
    ax1.bar(names, ppl, color=colors)
    ax1.set_ylabel("Test perplexity (lower is better)")
    ax1.set_title("Test-set perplexity by FFN variant")
    ax1.tick_params(axis="x", rotation=30)

    ax2.bar(names, bleu, color=colors)
    ax2.set_ylabel("Test BLEU (higher is better)")
    ax2.set_title("Test-set BLEU by FFN variant")
    ax2.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_expert_load_distribution(out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(EXPERT_USAGE_JA), figsize=(4.2 * len(EXPERT_USAGE_JA), 4), squeeze=False)

    for ax, (variant, layers) in zip(axes[0], EXPERT_USAGE_JA.items()):
        arr = np.array(layers)  # (n_layers, n_experts)
        overall_load = arr.mean(axis=0)  # average utilization per expert, across layers
        n_experts = len(overall_load)
        ax.bar(range(n_experts), overall_load, color=plt.cm.plasma(np.linspace(0.2, 0.8, n_experts)))
        ax.axhline(1.0 / n_experts, color="gray", linestyle="--", linewidth=1, label="perfectly balanced")
        ax.set_title(variant)
        ax.set_xlabel("expert")
        ax.set_ylabel("avg. fraction of tokens routed here")
        ax.set_xticks(range(n_experts))
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)

    fig.suptitle("Overall expert load distribution (averaged across layers, Japanese input)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = Path("assets/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_variant_comparison(out_dir / "part1_variant_comparison.png")
    print(f"saved {out_dir / 'part1_variant_comparison.png'}")

    plot_expert_load_distribution(out_dir / "part1_expert_load_distribution.png")
    print(f"saved {out_dir / 'part1_expert_load_distribution.png'}")


if __name__ == "__main__":
    main()
