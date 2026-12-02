"""Part 2 reuses Part 1's dense-baseline (FFN variant 1) decoder-only
transformer completely unchanged — same attention/norm/positional layers,
same FFN, same causal decoder stack. Only the tokenizer/vocab and dataset
differ between parts, so there's nothing architecture-specific to
reimplement here; this module just re-exports the Part 1 classes under
src/part2/ so Part 2's training script has a variant-1-only import that
doesn't reach across into part1's MoE-specific config fields.
"""

from src.part1.config import TransformerConfig
from src.part1.model import DecoderOnlyTransformer

__all__ = ["TransformerConfig", "DecoderOnlyTransformer"]
