"""Part 1 test-set evaluation: for each of the 5 FFN variants, downloads
its trained checkpoint from HuggingFace and reports perplexity
(teacher-forced cross-entropy over the test split, same definition used
during training) and BLEU (greedy decoding vs. the reference translation,
via sacrebleu) on belumind's held-out test split.

Usage:
    uv run python -m src.part1.evaluate --config configs/part1_eval.yaml
"""

import argparse
import json
import math
from pathlib import Path
from typing import Optional

import sacrebleu
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from huggingface_hub import hf_hub_download

from src.part1.config import TransformerConfig
from src.part1.model import DecoderOnlyTransformer
from src.part1.tokenizer import TranslationTokenizer
from src.utils import IGNORE_INDEX, get_device, load_yaml_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Part 1 FFN variants on the test set")
    parser.add_argument("--config", type=str, default="configs/part1_eval.yaml")
    return parser.parse_args()


def load_variant_model(repo_id: str, variant_name: str, device: torch.device) -> DecoderOnlyTransformer:
    path = hf_hub_download(repo_id=repo_id, filename=f"{variant_name}/final.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = DecoderOnlyTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def compute_perplexity(model, tokenizer: TranslationTokenizer, test_pairs, n_ctx: int, device: torch.device):
    total_loss, total_tokens = 0.0, 0
    for row in test_pairs:
        ex = tokenizer.encode_pair(row["src_lang"], row["src_text"], row["tgt_text"], n_ctx=n_ctx)
        input_ids = ex.input_ids.unsqueeze(0).to(device)
        labels = ex.labels.unsqueeze(0).to(device)
        pad_mask = ex.pad_mask.unsqueeze(0).to(device)
        logits = model(input_ids, pad_mask=pad_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += int((labels != IGNORE_INDEX).sum().item())
    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss, math.exp(min(avg_loss, 20))


@torch.no_grad()
def generate_greedy(
    model, tokenizer: TranslationTokenizer, src_lang: str, src_text: str, n_ctx: int, device: torch.device, max_new_tokens: int
) -> str:
    prompt = tokenizer.encode_prompt(src_lang, src_text, max_src_tokens=n_ctx // 2)
    input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
    generated = []
    for _ in range(max_new_tokens):
        if input_ids.size(1) >= n_ctx:
            break
        logits = model(input_ids)
        next_id = int(logits[0, -1].argmax().item())
        if next_id == tokenizer.eos_id:
            break
        generated.append(next_id)
        input_ids = torch.cat([input_ids, torch.tensor([[next_id]], device=device)], dim=1)
    return tokenizer.decode(generated)


def main(config_path: Optional[str] = None) -> None:
    config_path = config_path or "configs/part1_eval.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["seed"])
    device = get_device()
    print(f"Device: {device}")

    tokenizer = TranslationTokenizer.load(config["tokenizer_path"])
    pairs = load_from_disk(config["pairs_dir"])
    test = pairs["test"]
    n = min(config["n_eval"], len(test)) if config.get("n_eval") else len(test)
    test = test.shuffle(seed=config["seed"]).select(range(n))
    print(f"Evaluating on {n} test pairs")

    results = {}
    for variant in config["variants"]:
        print(f"\n=== {variant} ===")
        model = load_variant_model(config["hf_repo_id"], variant, device)

        avg_loss, ppl = compute_perplexity(model, tokenizer, test, config["n_ctx"], device)
        print(f"  perplexity={ppl:.2f} (avg_loss={avg_loss:.4f})")

        hyps, refs = [], []
        for row in test:
            hyp = generate_greedy(model, tokenizer, row["src_lang"], row["src_text"], config["n_ctx"], device, config["max_new_tokens"])
            hyps.append(hyp)
            refs.append(row["tgt_text"])
        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        print(f"  BLEU={bleu:.2f}")

        results[variant] = {"perplexity": ppl, "avg_loss": avg_loss, "bleu": bleu, "n_examples": n}

    out_path = Path(config["results_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
