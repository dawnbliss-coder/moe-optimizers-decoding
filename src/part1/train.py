"""Training loop for Part 1's decoder-only transformer (any of the 5 FFN
variants). One config file per variant (configs/part1_variant{1..5}.yaml)
shares a common base (configs/part1_base.yaml) so architecture and the
training *token* budget stay identical across variants — the assignment
requires exactly that for the ablation to be meaningful, so training stops
on a token count (`max_train_tokens`), not an epoch or step count.

Usage:
    uv run python -m src.part1.train --config configs/part1_variant2.yaml
"""

import argparse
import math
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import wandb
from datasets import load_from_disk
from torch.utils.data import DataLoader

from src.part1.config import TransformerConfig
from src.part1.dataset import TranslationDataset, collate
from src.part1.model import DecoderOnlyTransformer
from src.part1.tokenizer import TranslationTokenizer
from src.utils import IGNORE_INDEX, get_device, load_yaml_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Part 1 decoder-only FFN-variant model")
    parser.add_argument("--config", type=str, default="configs/part1_variant1.yaml")
    return parser.parse_args()


def build_model_config(config: dict, tokenizer: TranslationTokenizer) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        pad_idx=tokenizer.pad_id,
        **config["model"],
        **config["ffn"],
    )


def build_dataloaders(config: dict, tokenizer: TranslationTokenizer, n_ctx: int):
    pairs = load_from_disk(config["paths"]["pairs_dir"])
    train_ds = TranslationDataset(pairs["train"], tokenizer, n_ctx)
    val_ds = TranslationDataset(pairs["validation"], tokenizer, n_ctx)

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
    pad_mask = batch["pad_mask"].to(device)
    logits = model(input_ids, pad_mask=pad_mask)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE_INDEX
    )


@torch.no_grad()
def evaluate(model: DecoderOnlyTransformer, loader: DataLoader, device: torch.device, max_batches: int):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        pad_mask = batch["pad_mask"].to(device)
        logits = model(input_ids, pad_mask=pad_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        n_target_tokens = int((labels != IGNORE_INDEX).sum().item())
        total_loss += loss.item()
        total_tokens += n_target_tokens
    model.train()
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 20))
    return avg_loss, perplexity


def save_checkpoint(model: DecoderOnlyTransformer, model_config: TransformerConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": asdict(model_config)}, path)


def main(config_path: Optional[str] = None) -> None:
    config_path = config_path or "configs/part1_variant1.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["training"]["seed"])
    device = get_device()
    print(f"Config: {config['name']} | device: {device}")

    tokenizer = TranslationTokenizer.load(config["paths"]["tokenizer_path"])
    model_config = build_model_config(config, tokenizer)
    model = DecoderOnlyTransformer(model_config).to(device)
    print(f"total params: {model.total_parameters():,} | active params: {model.active_parameters():,}")

    train_loader, val_loader = build_dataloaders(config, tokenizer, model_config.n_ctx)

    train_cfg = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], betas=(0.9, 0.95), weight_decay=train_cfg["weight_decay"]
    )
    approx_total_steps = max(
        1, train_cfg["max_train_tokens"] // (train_cfg["batch_size"] * model_config.n_ctx)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(train_cfg["warmup_steps"], approx_total_steps)
    )

    wandb_cfg = config["wandb"]
    use_wandb = wandb_cfg.get("enabled", True)
    if use_wandb:
        wandb.init(
            project=wandb_cfg["project"],
            entity=wandb_cfg.get("entity"),
            name=config["name"],
            config=config,
            tags=[f"ffn_variant_{model_config.ffn_variant}"],
        )

    checkpoint_dir = Path(config["paths"]["checkpoint_dir"]) / config["name"]

    model.train()
    step, tokens_seen = 0, 0
    max_tokens = train_cfg["max_train_tokens"]
    log_every, eval_every = train_cfg["log_every"], train_cfg["eval_every"]

    while tokens_seen < max_tokens:
        for batch in train_loader:
            if tokens_seen >= max_tokens:
                break

            loss = compute_loss(model, batch, device)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            optimizer.step()
            scheduler.step()

            tokens_seen += int(batch["pad_mask"].sum().item())
            step += 1

            if step % log_every == 0:
                train_ppl = math.exp(min(loss.item(), 20))
                print(f"step {step} | tokens {tokens_seen:,}/{max_tokens:,} | loss {loss.item():.4f} | ppl {train_ppl:.2f}")
                if use_wandb:
                    wandb.log(
                        {
                            "train/loss": loss.item(),
                            "train/perplexity": train_ppl,
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/grad_norm": float(grad_norm),
                            "train/tokens_seen": tokens_seen,
                        },
                        step=step,
                    )

            if step % eval_every == 0:
                val_loss, val_ppl = evaluate(model, val_loader, device, train_cfg["eval_batches"])
                print(f"  [eval] step {step} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")
                if use_wandb:
                    wandb.log({"val/loss": val_loss, "val/perplexity": val_ppl, "train/tokens_seen": tokens_seen}, step=step)
                save_checkpoint(model, model_config, checkpoint_dir / "latest.pt")

    val_loss, val_ppl = evaluate(model, val_loader, device, train_cfg["eval_batches"])
    print(f"Final | step {step} | tokens {tokens_seen:,} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")
    if use_wandb:
        wandb.log({"val/loss": val_loss, "val/perplexity": val_ppl, "train/tokens_seen": tokens_seen}, step=step)
        wandb.finish()

    save_checkpoint(model, model_config, checkpoint_dir / "final.pt")
    print(f"Saved final checkpoint to {checkpoint_dir / 'final.pt'}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
