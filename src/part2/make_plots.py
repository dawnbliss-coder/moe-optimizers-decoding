"""Builds Part 2's val-loss-vs-tokens and BLEU-vs-tokens comparison plots
from the real WandB training histories of all 4 optimizer runs (see
assets/part2_wandb_history.json, fetched via the WandB API).

Usage:
    uv run python -m src.part2.make_plots
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

OPTIMIZER_LABELS = {
    "part2_adamw": "AdamW",
    "part2_mars": "MARS",
    "part2_lion": "Lion",
    "part2_muon": "Muon",
}


def main() -> None:
    with open("assets/part2_wandb_history.json") as f:
        history = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for run_name, rows in history.items():
        label = OPTIMIZER_LABELS.get(run_name, run_name)
        tokens = [r["train/tokens_seen"] for r in rows]
        val_loss = [r["val/loss"] for r in rows]
        val_bleu = [r["val/bleu"] for r in rows]

        ax1.plot(tokens, val_loss, marker="o", label=label)
        ax2.plot(tokens, val_bleu, marker="o", label=label)

    ax1.set_xlabel("Tokens seen")
    ax1.set_ylabel("Validation loss")
    ax1.set_title("Validation loss vs. tokens")
    ax1.legend()

    ax2.set_xlabel("Tokens seen")
    ax2.set_ylabel("Test BLEU")
    ax2.set_title("Test BLEU vs. tokens")
    ax2.legend()

    fig.tight_layout()
    out_path = Path("assets/plots/part2_optimizer_comparison.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
