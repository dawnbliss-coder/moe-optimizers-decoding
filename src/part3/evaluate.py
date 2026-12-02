"""Part 3 evaluation: runs each decoding configuration over the ROCStories
eval set, computing corpus-level self-perplexity, reference token-match
accuracy, and unigram precision/recall/F1 per configuration (see metrics.py
for exact definitions), and saving each configuration's raw generations
alongside the metrics.

Usage:
    uv run python -m src.part3.evaluate --config configs/part3_eval.yaml
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

from datasets import load_from_disk

from src.part3.decoding import beam_search, greedy_decode, top_k_decode, top_p_decode
from src.part3.metrics import corpus_perplexity, token_match_accuracy, unigram_prf1
from src.part3.model import load_pythia
from src.utils import get_device, load_yaml_config, set_seed

STRATEGY_FNS = {
    "greedy": greedy_decode,
    "top_k": top_k_decode,
    "top_p": top_p_decode,
    "beam": beam_search,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Part 3 decoding strategies")
    parser.add_argument("--config", type=str, default="configs/part3_eval.yaml")
    return parser.parse_args()


def _run_config(model, tokenizer, eval_set, strategy: str, params: dict, max_new_tokens: int, device):
    fn = STRATEGY_FNS[strategy]
    eos = tokenizer.eos_token_id
    generations, all_logprobs, ref_ids = [], [], []

    for ex in eval_set:
        prompt_ids = tokenizer(ex["prompt"], return_tensors="pt").input_ids.to(device)
        result = fn(model, prompt_ids, max_new_tokens=max_new_tokens, eos_token_id=eos, **params)
        generations.append(result.token_ids)
        all_logprobs.append(result.token_logprobs)
        ref_ids.append(tokenizer(ex["continuation"], add_special_tokens=False).input_ids)

    ppl = corpus_perplexity(all_logprobs)
    acc = token_match_accuracy(generations, ref_ids)
    precision, recall, f1 = unigram_prf1(generations, ref_ids)
    return generations, ppl, acc, precision, recall, f1


def main(config_path: Optional[str] = None) -> None:
    config_path = config_path or "configs/part3_eval.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["seed"])
    device = get_device()

    print(f"Loading Pythia-160M on {device} ...")
    model, tokenizer = load_pythia(device)

    eval_set = load_from_disk(config["eval_dir"])
    if config.get("n_eval") is not None:
        eval_set = eval_set.select(range(min(config["n_eval"], len(eval_set))))
    print(f"Evaluating on {len(eval_set)} examples")

    gen_dir = Path(config["generations_dir"])
    gen_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for cfg in config["decoding_configs"]:
        name = cfg["name"]
        print(f"Running {name} ...")
        t0 = time.time()
        generations, ppl, acc, precision, recall, f1 = _run_config(
            model, tokenizer, eval_set, cfg["strategy"], cfg.get("params", {}), config["max_new_tokens"], device
        )
        elapsed = time.time() - t0
        results[name] = {
            "strategy": cfg["strategy"],
            "params": cfg.get("params", {}),
            "perplexity": ppl,
            "accuracy": acc,
            "unigram_precision": precision,
            "unigram_recall": recall,
            "unigram_f1": f1,
            "seconds": elapsed,
            "n_examples": len(eval_set),
        }
        print(
            f"  perplexity={ppl:.3f}  accuracy={acc:.4f}  "
            f"P={precision:.4f}  R={recall:.4f}  F1={f1:.4f}  time={elapsed:.1f}s"
        )

        with open(gen_dir / f"{name}.jsonl", "w") as f:
            for ex, g_ids in zip(eval_set, generations):
                text = tokenizer.decode(g_ids)
                f.write(json.dumps({"prompt": ex["prompt"], "reference": ex["continuation"], "generated": text}) + "\n")

    results_path = Path(config["results_path"])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved metrics to {results_path}")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)