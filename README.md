# Advanced NLP — Assignment 2

Monsoon 2026. Mixture of Experts, Optimizers, and Decoding Strategies.

## Setup

```bash
uv sync
```

## Structure

- `src/part1/` — Mixture of Experts (decoder-only transformer, 5 FFN variants)
- `src/part2/` — Optimizers (custom `torch.optim.Optimizer` subclasses)
- `src/part3/` — Decoding strategies (greedy, top-k, top-p, beam search on Pythia-160M)
- `src/utils.py` — shared helper functions
- `configs/` — YAML hyperparameter configs
- `assets/` — small auxiliary files (plots, etc.)

## Usage

```bash
uv run main.py --part 1 --config configs/part1_dense.yaml
```

## Links

All checkpoints and runs below are public.

- HuggingFace: [priyanka42875/anlp-a2-part1-moe](https://huggingface.co/priyanka42875/anlp-a2-part1-moe) · [priyanka42875/anlp-a2-part2-optimizers](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers)
- WandB: [anlp-a2-part1-moe](https://wandb.ai/priyanka42875-international-institute-of-information-tec/anlp-a2-part1-moe) · [anlp-a2-part2-optimizers](https://wandb.ai/priyanka42875-international-institute-of-information-tec/anlp-a2-part2-optimizers)

### Part 1 — Mixture of Experts

| Variant | HuggingFace Checkpoint |
|---|---|
| 1. Dense MLP | [variant1_dense_mlp/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part1-moe/blob/main/variant1_dense_mlp/final.pt) |
| 2. MoE 4 experts, 1 active | [variant2_moe_4experts_top1/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part1-moe/blob/main/variant2_moe_4experts_top1/final.pt) |
| 3. MoE 4 experts, 2 active | [variant3_moe_4experts_top2/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part1-moe/blob/main/variant3_moe_4experts_top2/final.pt) |
| 4. MoE 1 shared + 3 routed (1 active) | [variant4_moe_1shared_3routed_top1/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part1-moe/blob/main/variant4_moe_1shared_3routed_top1/final.pt) |
| 5. MoE 4 experts, 2 active, active-params matched | [variant5_moe_4experts_top2_active_matched/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part1-moe/blob/main/variant5_moe_4experts_top2_active_matched/final.pt) |

### Part 2 — Optimizers

| Optimizer | Category | HuggingFace Checkpoint |
|---|---|---|
| AdamW | AdamW | [part2_adamw/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_adamw/final.pt) |
| MARS | Variance-reduced AdamW | [part2_mars/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_mars/final.pt) |
| Lion | Memory-efficient | [part2_lion/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_lion/final.pt) |
| Muon | Matrix-based | [part2_muon/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_muon/final.pt) |

#### Part 2 bonus sweep checkpoints

| Run | HuggingFace Checkpoint |
|---|---|
| Lion, lr=3e-5 | [part2_lion_lr3e-5/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_lion_lr3e-5/final.pt) |
| Lion, lr=3e-4 | [part2_lion_lr3e-4/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_lion_lr3e-4/final.pt) |
| MARS, gamma=0.1 | [part2_mars_gamma0.1/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_mars_gamma0.1/final.pt) |
| MARS, gamma=0.3 | [part2_mars_gamma0.3/final.pt](https://huggingface.co/priyanka42875/anlp-a2-part2-optimizers/blob/main/part2_mars_gamma0.3/final.pt) |

### Part 3 — Decoding Strategies

Base model: `EleutherAI/Pythia-160M` (no finetuning checkpoint needed).

## Results

- `report.pdf` — full writeup covering all 3 parts
- `assets/part1_test_results.json` — Part 1 test-set perplexity/BLEU per FFN variant
- `assets/expert_heatmaps/` — Part 1 per-language expert-activation heatmaps + raw usage data
- `assets/part2_wandb_history.json` — Part 2 full training histories (val loss/BLEU vs. tokens) per optimizer
- `assets/part2_bonus_sweep_history.json` — Part 2 bonus hyperparameter sweep histories (Lion lr, MARS gamma)
- `assets/part3_results.json` / `assets/part3_beam_benchmark.json` — Part 3 perplexity/accuracy and beam-width timing
- `assets/plots/` — all summary plots, including the bonus sweep plots (`part2_bonus_lion_sweep.png`, `part2_bonus_mars_sweep.png`)
- `data/part3/generations/*.jsonl` — raw generations per decoding strategy (1000 examples each)

### Part 2 bonus — hyperparameter sweep

Swept Lion's learning rate (3e-5, 1e-4 original, 3e-4) and MARS's gamma (0.025 original, 0.1, 0.3), same architecture/data/token budget as the main runs. Configs: `configs/part2_lion_lr3e-5.yaml`, `configs/part2_lion_lr3e-4.yaml`, `configs/part2_mars_gamma0.1.yaml`, `configs/part2_mars_gamma0.3.yaml`. Plots: `src/part2/make_bonus_plots.py`.
