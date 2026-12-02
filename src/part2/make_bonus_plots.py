"""Builds the bonus hyperparameter-sweep plots: Lion learning-rate sweep and
MARS gamma sweep, each as its own graph, from
assets/part2_bonus_sweep_history.json (fetched via the WandB API).

Usage:
    uv run python -m src.part2.make_bonus_plots
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

LION_RUNS = {
    "part2_lion_lr3e-5": "lr=3e-5",
    "part2_lion": "lr=1e-4 (original)",
    "part2_lion_lr3e-4": "lr=3e-4",
}

MARS_RUNS = {
    "part2_mars": "gamma=0.025 (original)",
    "part2_mars_gamma0.1": "gamma=0.1",
    "part2_mars_gamma0.3": "gamma=0.3",
}


def _plot_sweep(history: dict, runs: dict, title: str, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for run_name, label in runs.items():
        rows = history[run_name]
        tokens = [r["train/tokens_seen"] for r in rows]
        val_loss = [r["val/loss"] for r in rows]
        val_bleu = [r["val/bleu"] for r in rows]

        ax1.plot(tokens, val_loss, marker="o", label=label)
        ax2.plot(tokens, val_bleu, marker="o", label=label)

    ax1.set_xlabel("Tokens seen")
    ax1.set_ylabel("Validation loss")
    ax1.set_title(f"{title}: validation loss vs. tokens")
    ax1.legend()

    ax2.set_xlabel("Tokens seen")
    ax2.set_ylabel("Test BLEU")
    ax2.set_title(f"{title}: test BLEU vs. tokens")
    ax2.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main() -> None:
    with open("assets/part2_bonus_sweep_history.json") as f:
        history = json.load(f)

    _plot_sweep(history, LION_RUNS, "Lion learning-rate sweep", Path("assets/plots/part2_bonus_lion_sweep.png"))
    _plot_sweep(history, MARS_RUNS, "MARS gamma sweep", Path("assets/plots/part2_bonus_mars_sweep.png"))


if __name__ == "__main__":
    main()
