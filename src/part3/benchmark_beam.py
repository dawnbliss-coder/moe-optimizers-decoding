"""Benchmarks beam search's wall-clock runtime vs. beam width, on a fixed
subset of the ROCStories eval set, to derive its empirical time complexity
with respect to beam width (per the assignment's request). Meant to run on
an otherwise-idle GPU machine -- wall-clock timing is only meaningful
without competing processes (the original Part 3 eval run's per-config
timings, from a contended local machine, were noted as unreliable for
exactly this reason).

Usage:
    uv run python -m src.part3.benchmark_beam --config configs/part3_beam_benchmark.yaml
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import torch
from datasets import load_from_disk

from src.part3.decoding import beam_search
from src.part3.model import load_pythia
from src.utils import get_device, load_yaml_config, set_seed


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark beam search runtime vs. beam width")
    parser.add_argument("--config", type=str, default="configs/part3_beam_benchmark.yaml")
    return parser.parse_args()


def main(config_path: Optional[str] = None) -> None:
    config_path = config_path or "configs/part3_beam_benchmark.yaml"
    config = load_yaml_config(config_path)
    set_seed(config["seed"])
    device = get_device()

    print(f"Loading Pythia-160M on {device} ...")
    model, tokenizer = load_pythia(device)
    eos = tokenizer.eos_token_id

    eval_set = load_from_disk(config["eval_dir"])
    n = min(config["n_samples"], len(eval_set))
    eval_set = eval_set.select(range(n))
    prompt_ids_list = [tokenizer(ex["prompt"], return_tensors="pt").input_ids.to(device) for ex in eval_set]
    print(f"Benchmarking on {n} prompts, widths {config['beam_widths']}")

    # Warm up CUDA (kernel compilation/selection, allocator's first cudaMalloc
    # calls) for every width being tested *before* timing starts -- otherwise
    # whichever width happens to run first absorbs all of that one-time cost
    # and looks artificially slower than the rest.
    print("Warming up ...")
    warmup_prompts = prompt_ids_list[: min(5, len(prompt_ids_list))]
    for width in config["beam_widths"]:
        for prompt_ids in warmup_prompts:
            beam_search(model, prompt_ids, max_new_tokens=config["max_new_tokens"], eos_token_id=eos, num_beams=width)
    _sync(device)

    results = {}
    for width in config["beam_widths"]:
        _sync(device)
        t0 = time.time()
        for prompt_ids in prompt_ids_list:
            beam_search(model, prompt_ids, max_new_tokens=config["max_new_tokens"], eos_token_id=eos, num_beams=width)
        _sync(device)
        elapsed = time.time() - t0
        per_example = elapsed / n
        results[width] = {"total_seconds": elapsed, "seconds_per_example": per_example, "n_examples": n}
        print(f"beam_width={width}: total={elapsed:.2f}s  per_example={per_example * 1000:.1f}ms")

    out_path = Path(config["results_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")

    base_width = config["beam_widths"][0]
    base = results[base_width]["seconds_per_example"]
    print(f"\nScaling relative to width={base_width}:")
    for width in config["beam_widths"]:
        ratio = results[width]["seconds_per_example"] / base
        print(f"  width={width}: {ratio:.2f}x  (width ratio: {width / base_width:.2f}x)")


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
