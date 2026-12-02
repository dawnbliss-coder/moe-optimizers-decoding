"""Perplexity and accuracy metrics for Part 3's decoding-strategy
comparison.

Perplexity: corpus-level self-perplexity of each strategy's own generated
continuation under the model — exp(-sum(all token logprobs) / sum(all
token counts)) — using the log-probabilities every function in decoding.py
already returns (no extra forward passes needed). This is the standard
way decoding strategies get compared for fluency/confidence (it's what
the nucleus-sampling paper itself reports); it does NOT compare against
the reference continuation at all.

Accuracy: position-wise token match rate between each strategy's own
generated continuation and the ROCStories reference continuation, over
the overlap length min(len(generated), len(reference)), micro-averaged
over the whole eval set. Unlike teacher-forced argmax accuracy (a
property of the model alone, identical for every decoding config), this
one is sensitive to which strategy actually produced the tokens — free-
running autoregressive generation means an early divergence cascades, so
this is a strict, order-sensitive measure, not a soft one like BLEU/ROUGE.
"""

import math
from collections import Counter
from typing import List


def corpus_perplexity(all_logprobs: List[List[float]]) -> float:
    total_logprob = sum(sum(lp) for lp in all_logprobs)
    total_tokens = sum(len(lp) for lp in all_logprobs)
    if total_tokens == 0:
        return float("inf")
    return math.exp(-total_logprob / total_tokens)


def token_match_accuracy(generated_ids: List[List[int]], reference_ids: List[List[int]]) -> float:
    matches, total = 0, 0
    for gen, ref in zip(generated_ids, reference_ids):
        n = min(len(gen), len(ref))
        total += n
        matches += sum(1 for i in range(n) if gen[i] == ref[i])
    return matches / total if total else 0.0

def unigram_prf1(
    generated_ids: List[List[int]], reference_ids: List[List[int]]
) -> tuple[float, float, float]:
    assert len(generated_ids) == len(reference_ids), "gen/ref length mismatch"
    if len(generated_ids) == 0:
        return 0.0, 0.0, 0.0

    precisions, recalls, f1s = [], [], []

    for gen, ref in zip(generated_ids, reference_ids):
        gen_counts = Counter(gen)
        ref_counts = Counter(ref)

        overlap = sum(min(c, ref_counts[tok]) for tok, c in gen_counts.items())

        p = overlap / len(gen) if len(gen) > 0 else 0.0
        r = overlap / len(ref) if len(ref) > 0 else 0.0

        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    n = len(precisions)
    return sum(precisions) / n, sum(recalls) / n, sum(f1s) / n