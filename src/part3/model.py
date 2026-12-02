"""Loads the pretrained `EleutherAI/pythia-160m` checkpoint. The
assignment bans `model.generate()` — every decoding strategy in
src/part3/decoding.py is built on `model.forward()` directly — but loading
the pretrained checkpoint itself via `transformers` is explicitly
permitted (only the decoding *loop* has to be from scratch).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "EleutherAI/pythia-160m"


def load_pythia(device: torch.device, dtype: torch.dtype = torch.float32):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, tokenizer
