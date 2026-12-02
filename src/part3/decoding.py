"""Decoding strategies for Part 3, built strictly on `model.forward()` —
`model.generate()` is banned by the assignment and never called here. Each
strategy reuses a KV cache (`transformers.cache_utils.DynamicCache`, what
`out.past_key_values` already is) across steps, so generating token t+1
costs one forward pass over a single new token rather than reprocessing
the whole sequence — this is exactly the caching `model.generate()` itself
relies on internally; we're just driving the loop by hand.
"""

from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F


@dataclass
class GenerationResult:
    token_ids: List[int]  # generated tokens only (prompt excluded); ends at <eos> if one was produced
    token_logprobs: List[float]  # model's full-softmax log-prob of each generated token (perplexity-ready)


def _prefill(model, prompt_ids: torch.Tensor):
    """One forward pass over the whole prompt; returns last-position
    logits (1, V) and the resulting KV cache."""
    out = model(input_ids=prompt_ids, use_cache=True)
    return out.logits[:, -1, :], out.past_key_values


def _step(model, next_input: torch.Tensor, past):
    """One forward pass over a single new token, reusing `past`."""
    out = model(input_ids=next_input, past_key_values=past, use_cache=True)
    return out.logits[:, -1, :], out.past_key_values


@torch.no_grad()
def greedy_decode(model, prompt_ids: torch.Tensor, max_new_tokens: int, eos_token_id: int) -> GenerationResult:
    logits, past = _prefill(model, prompt_ids)
    generated, logprobs = [], []

    for _ in range(max_new_tokens):
        log_probs = F.log_softmax(logits, dim=-1)
        next_id = int(logits.argmax(dim=-1).item())

        generated.append(next_id)
        logprobs.append(float(log_probs[0, next_id]))
        if next_id == eos_token_id:
            break

        logits, past = _step(model, torch.tensor([[next_id]], device=prompt_ids.device), past)

    return GenerationResult(generated, logprobs)


@torch.no_grad()
def top_k_decode(
    model, prompt_ids: torch.Tensor, max_new_tokens: int, eos_token_id: int, k: int = 50, temperature: float = 1.0
) -> GenerationResult:
    logits, past = _prefill(model, prompt_ids)
    generated, logprobs = [], []

    for _ in range(max_new_tokens):
        scaled = logits / temperature
        topk_vals, topk_idx = scaled.topk(min(k, scaled.size(-1)), dim=-1)
        probs = F.softmax(topk_vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        next_id = int(topk_idx.gather(-1, choice).item())

        # Log-probability under the model's actual (full-vocab) distribution,
        # not the truncated top-k one, so perplexity is comparable across
        # decoding strategies.
        log_probs = F.log_softmax(logits, dim=-1)
        generated.append(next_id)
        logprobs.append(float(log_probs[0, next_id]))
        if next_id == eos_token_id:
            break

        logits, past = _step(model, torch.tensor([[next_id]], device=prompt_ids.device), past)

    return GenerationResult(generated, logprobs)


@torch.no_grad()
def top_p_decode(
    model, prompt_ids: torch.Tensor, max_new_tokens: int, eos_token_id: int, p: float = 0.9, temperature: float = 1.0
) -> GenerationResult:
    logits, past = _prefill(model, prompt_ids)
    generated, logprobs = [], []

    for _ in range(max_new_tokens):
        scaled = logits / temperature
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative = sorted_probs.cumsum(dim=-1)

        # Remove tokens whose cumulative probability *before* including them
        # already reached p — i.e. keep the smallest nucleus whose total
        # probability is >= p. Index 0 is never removed (its prefix sum is 0).
        remove_mask = (cumulative - sorted_probs) > p
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))

        probs = F.softmax(sorted_logits, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        next_id = int(sorted_idx.gather(-1, choice).item())

        log_probs = F.log_softmax(logits, dim=-1)
        generated.append(next_id)
        logprobs.append(float(log_probs[0, next_id]))
        if next_id == eos_token_id:
            break

        logits, past = _step(model, torch.tensor([[next_id]], device=prompt_ids.device), past)

    return GenerationResult(generated, logprobs)


@torch.no_grad()
def beam_search(
    model,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    num_beams: int = 4,
    length_penalty: float = 1.0,
) -> GenerationResult:
    """Standard beam search: at every step, score all `num_beams * vocab_size`
    (parent beam, next token) candidates by cumulative log-probability and
    keep the global top `num_beams`. A beam that has already produced <eos>
    is frozen — its only "continuation" is forced to be another <eos> at
    zero additional log-prob — so it survives unchanged instead of being
    lost or corrupted by further expansion. Final ranking length-normalizes
    each beam's score (divides by length^length_penalty) so beam search
    doesn't systematically prefer shorter completions."""
    device = prompt_ids.device

    logits, past = _prefill(model, prompt_ids)
    vocab_size = logits.size(-1)

    log_probs = F.log_softmax(logits, dim=-1)  # (1, V)
    top_logprobs, top_ids = log_probs.topk(num_beams, dim=-1)  # (1, num_beams)

    beam_scores = top_logprobs.squeeze(0).clone()  # (num_beams,)
    beam_tokens = [[int(t)] for t in top_ids.squeeze(0).tolist()]
    beam_logprob_hist = [[float(s)] for s in beam_scores.tolist()]
    is_done = top_ids.squeeze(0) == eos_token_id  # (num_beams,)

    past.batch_repeat_interleave(num_beams)  # batch=1 prompt cache -> batch=num_beams
    cur_input = top_ids.squeeze(0).unsqueeze(-1)  # (num_beams, 1)

    for _ in range(max_new_tokens - 1):
        if bool(is_done.all()):
            break

        step_logits, past = _step(model, cur_input, past)  # (num_beams, V)
        step_log_probs = F.log_softmax(step_logits, dim=-1)

        if bool(is_done.any()):
            step_log_probs = step_log_probs.clone()
            step_log_probs[is_done] = float("-inf")
            step_log_probs[is_done, eos_token_id] = 0.0

        candidate_scores = (beam_scores.unsqueeze(-1) + step_log_probs).view(-1)  # (num_beams * V,)
        top_scores, top_indices = candidate_scores.topk(num_beams)
        parent_beam = torch.div(top_indices, vocab_size, rounding_mode="floor")
        chosen_token = top_indices % vocab_size

        beam_tokens = [beam_tokens[int(parent_beam[j])] + [int(chosen_token[j])] for j in range(num_beams)]
        beam_logprob_hist = [
            beam_logprob_hist[int(parent_beam[j])]
            + [float(step_log_probs[int(parent_beam[j]), int(chosen_token[j])])]
            for j in range(num_beams)
        ]
        is_done = is_done[parent_beam] | (chosen_token == eos_token_id)
        beam_scores = top_scores

        past.reorder_cache(parent_beam)
        cur_input = chosen_token.unsqueeze(-1)

    lengths = torch.tensor([len(t) for t in beam_tokens], dtype=torch.float, device=device)
    normalized_scores = beam_scores / (lengths**length_penalty)
    best = int(normalized_scores.argmax())

    tokens, logprobs = beam_tokens[best], beam_logprob_hist[best]
    if eos_token_id in tokens:
        cut = tokens.index(eos_token_id) + 1
        tokens, logprobs = tokens[:cut], logprobs[:cut]

    return GenerationResult(tokens, logprobs)
