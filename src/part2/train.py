"""Training loop for Part 2's optimizer comparison. One config per
optimizer (configs/part2_{adamw,mars,lion,muon}.yaml) shares a
common base (configs/part2_base.yaml) so the model architecture (dense
FFN variant 1, matching Part 1's baseline) and the training budget are
identical across optimizers -- the assignment trains "up to 1x the
dataset" tokens, which here is exactly one pass over the pre-chunked
training blocks (see src/part2/prepare_data.py), logging validation
loss/perplexity and test BLEU every 0.1x of that pass (10 evenly spaced
checkpoints).

Usage:
    uv run python -m src.part2.train --config configs/part2_adamw.yaml
"""

import argparse
import math
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import sacrebleu
import torch
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader

from src.part1.tokenizer import TranslationTokenizer
from src.part2.dataset import LMBlockDataset, collate
from src.part2.model import DecoderOnlyTransformer, TransformerConfig
from src.part2.optimizers.build import build_optimizer
from src.utils import get_device, load_yaml_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Part 2 optimizer-comparison model")
    parser.add_argument("--config", type=str, default="configs/part2_adamw.yaml")
    return parser.parse_args()


def build_model_config(config: dict, vocab_size: int, pad_idx: int) -> TransformerConfig:
    return TransformerConfig(vocab_size=vocab_size, pad_idx=pad_idx, ffn_variant=1, **config["model"])


def build_dataloaders(config: dict):
    chunks_dir = Path(config["paths"]["chunks_dir"])
    train_ds = LMBlockDataset(np.load(chunks_dir / "train.npy"))
    val_ds = LMBlockDataset(np.load(chunks_dir / "validation.npy"))

    train_loader = DataLoader(
        train_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate,
        num_workers=config["training"]["num_workers"],
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        collate_fn=collate,
        num_workers=config["training"]["num_workers"],
    )
    return train_loader, val_loader


def lr_lambda_factory(warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = min((step - warmup_steps) / max(1, total_steps - warmup_steps), 1.0)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    return lr_lambda


def compute_loss(model: DecoderOnlyTransformer, batch: dict, device: torch.device) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    logits = model(input_ids)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


@torch.no_grad()
def evaluate(model: DecoderOnlyTransformer, loader: DataLoader, device: torch.device, max_batches: int):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum")
        total_loss += loss.item()
        total_tokens += labels.numel()
    model.train()
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 20))
    return avg_loss, perplexity


@torch.no_grad()
def compute_test_bleu(
    model: DecoderOnlyTransformer,
    tokenizer: TranslationTokenizer,
    test_blocks: np.ndarray,
    device: torch.device,
    prompt_len: int,
    gen_len: int,
) -> float:
    """browndw isn't a parallel/translation corpus, so there's no natural
    (prompt, reference) pair to score BLEU against -- we construct one the
    standard LM-eval way: take the first `prompt_len` tokens of each
    held-out test block as the prompt, greedily generate `gen_len` new
    tokens, and score against the block's own next `gen_len` tokens as the
    reference continuation."""
    model.eval()
    hyps, refs = [], []
    for block in test_blocks:
        prompt_ids = torch.tensor(block[:prompt_len], dtype=torch.long, device=device).unsqueeze(0)
        reference_ids = block[prompt_len : prompt_len + gen_len].tolist()

        generated = []
        cur = prompt_ids
        for _ in range(gen_len):
            logits = model(cur)
            next_id = int(logits[0, -1].argmax().item())
            generated.append(next_id)
            cur = torch.cat([cur, torch.tensor([[next_id]], device=device)], dim=1)

        hyps.append(tokenizer.decode(generated))
        refs.append(tokenizer.decode(reference_ids))

    model.train()
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def save_checkpoint(model: DecoderOnlyTransformer, model_config: TransformerConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": asdict(model_config)}, path)


def main(config_path: Optional[str] = None) -> None:
    config_path = config_path or "configs/part2_adamw.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["training"]["seed"])
    device = get_device()
    print(f"Config: {config['name']} | device: {device}")

    tokenizer = TranslationTokenizer.load(config["paths"]["tokenizer_path"])
    model_config = build_model_config(config, vocab_size=tokenizer.vocab_size, pad_idx=tokenizer.pad_id)
    model = DecoderOnlyTransformer(model_config).to(device)
    print(f"total params: {model.total_parameters():,}")

    train_loader, val_loader = build_dataloaders(config)

    bleu_cfg = config["training"]
    test_blocks = np.load(Path(config["paths"]["chunks_dir"]) / "test.npy")
    rng = np.random.default_rng(config["training"]["seed"])
    bleu_sample = test_blocks[rng.choice(len(test_blocks), size=min(bleu_cfg.get("bleu_n_samples", 50), len(test_blocks)), replace=False)]
    bleu_prompt_len = bleu_cfg.get("bleu_prompt_len", 64)
    bleu_gen_len = bleu_cfg.get("bleu_gen_len", 64)

    total_steps = len(train_loader)  # one epoch over train_loader == "1x dataset tokens"
    eval_every = max(1, total_steps // 10)  # 10 checkpoints, i.e. every 0.1x
    tokens_per_step = config["training"]["batch_size"] * model_config.n_ctx
    print(f"total_steps (1x dataset) = {total_steps:,} | eval every {eval_every:,} steps (0.1x)")

    train_cfg = config["training"]
    opt_cfg = config["optimizer"]
    optimizer = build_optimizer(model, opt_cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(train_cfg["warmup_steps"], total_steps)
    )

    wandb_cfg = config["wandb"]
    use_wandb = wandb_cfg.get("enabled", True)
    if use_wandb:
        wandb.init(
            project=wandb_cfg["project"],
            entity=wandb_cfg.get("entity"),
            name=config["name"],
            config=config,
            tags=[f"optimizer_{opt_cfg['type']}"],
        )

    checkpoint_dir = Path(config["paths"]["checkpoint_dir"]) / config["name"]

    model.train()
    step, tokens_seen = 0, 0
    log_every = train_cfg["log_every"]

    for batch in train_loader:
        loss = compute_loss(model, batch, device)
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        step += 1
        tokens_seen += tokens_per_step

        if step % log_every == 0:
            train_ppl = math.exp(min(loss.item(), 20))
            print(f"step {step}/{total_steps} | tokens {tokens_seen:,} | loss {loss.item():.4f} | ppl {train_ppl:.2f}")
            if use_wandb:
                wandb.log(
                    {
                        "train/loss": loss.item(),
                        "train/perplexity": train_ppl,
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/grad_norm": float(grad_norm),
                        "train/tokens_seen": tokens_seen,
                        "train/tokens_fraction": tokens_seen / (total_steps * tokens_per_step),
                    },
                    step=step,
                )

        if step % eval_every == 0:
            val_loss, val_ppl = evaluate(model, val_loader, device, train_cfg["eval_batches"])
            val_bleu = compute_test_bleu(model, tokenizer, bleu_sample, device, bleu_prompt_len, bleu_gen_len)
            print(
                f"  [eval] step {step} | tokens_fraction {tokens_seen / (total_steps * tokens_per_step):.2f} "
                f"| val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f} | val_bleu {val_bleu:.2f}"
            )
            if use_wandb:
                wandb.log(
                    {
                        "val/loss": val_loss,
                        "val/perplexity": val_ppl,
                        "val/bleu": val_bleu,
                        "train/tokens_seen": tokens_seen,
                        "train/tokens_fraction": tokens_seen / (total_steps * tokens_per_step),
                    },
                    step=step,
                )
            save_checkpoint(model, model_config, checkpoint_dir / "latest.pt")

    val_loss, val_ppl = evaluate(model, val_loader, device, train_cfg["eval_batches"])
    val_bleu = compute_test_bleu(model, tokenizer, bleu_sample, device, bleu_prompt_len, bleu_gen_len)
    print(f"Final | step {step} | tokens {tokens_seen:,} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f} | val_bleu {val_bleu:.2f}")
    if use_wandb:
        wandb.log({"val/loss": val_loss, "val/perplexity": val_ppl, "val/bleu": val_bleu, "train/tokens_seen": tokens_seen}, step=step)
        wandb.finish()

    save_checkpoint(model, model_config, checkpoint_dir / "final.pt")
    print(f"Saved final checkpoint to {checkpoint_dir / 'final.pt'}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
