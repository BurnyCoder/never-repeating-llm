"""Public package exports for the never-repeating token decoding study.

Local explanation:
    Re-exports the top-level configuration, decoding processor, and pipeline entry
    point so callers and CLI scripts share one consistent import surface.

Global context:
    Part of the `never_repeating_llm` package implementing open-ended
    generated-only unique-token greedy decoding on Qwen/Qwen3.5-2B.
"""

from never_repeating_llm.config import PromptSpec, RunConfig, load_prompts, load_run_config
from never_repeating_llm.decoder import (
    NeverRepeatGeneratedLogitsProcessor,
    StepRecord,
    StopFileStoppingCriteria,
)

__all__ = [
    "NeverRepeatGeneratedLogitsProcessor",
    "PromptSpec",
    "RunConfig",
    "StepRecord",
    "StopFileStoppingCriteria",
    "load_prompts",
    "load_run_config",
]
