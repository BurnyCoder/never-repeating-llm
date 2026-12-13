"""Model loading, Qwen 3.5 chat-template formatting, and stop-token resolution.

Local explanation:
    Loads `Qwen/Qwen3.5-2B` in exact `bfloat16` onto CUDA from the local shared
    Hugging Face cache, renders user prompts with `enable_thinking=False`, and
    collects all EOS/stop token IDs plus tokenizer special token IDs.

Global context:
    Isolates Hugging Face model-class and tokenizer details from decoding and
    logging logic so `decoder.py` remains pure and unit-testable without GPU
    weights.

References:
    - Qwen/Qwen3.5-2B model card: https://huggingface.co/Qwen/Qwen3.5-2B
    - HF `AutoTokenizer.apply_chat_template`:
      https://huggingface.co/docs/transformers/main/en/chat_templating
    - HF `Qwen3_5ForConditionalGeneration`:
      https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_5
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3_5ForConditionalGeneration

from never_repeating_llm.config import RunConfig


@dataclass
class LoadedModelBundle:
    """Loaded Qwen 3.5 model, tokenizer, resolved vocab sizes, and stop token sets.

    Local explanation:
        Bundles every model-derived constant needed by `runner.py` and
        `NeverRepeatGeneratedLogitsProcessor` so vocab padding boundaries and
        EOS IDs are computed once in a single authoritative place.

    Global context:
        Prevents accidental drift between `len(tokenizer)` (248,077 defined IDs)
        and `text_config.vocab_size` (248,320 padded embedding rows) in Qwen 3.5.
    """

    model: Any
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    vocab_size: int
    valid_vocab_size: int
    suppressed_eos_ids: set[int]
    special_token_ids: set[int]
    pad_token_id: int


def resolve_dtype(dtype_name: str) -> torch.dtype:
    """Map a string precision label (`bfloat16`, `float16`, `float32`) to `torch.dtype`."""
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Expected one of {sorted(mapping)}.")
    return mapping[dtype_name]


def format_chat_prompt(
    tokenizer: PreTrainedTokenizerBase,
    user_prompt: str,
    *,
    enable_thinking: bool = False,
) -> str:
    """Render a single-turn user message via Qwen 3.5's official chat template.

    Local explanation:
        Wraps `user_prompt` in standard chat-role format and calls
        `tokenizer.apply_chat_template(..., add_generation_prompt=True,
        enable_thinking=enable_thinking)`. For `enable_thinking=False`, Qwen 3.5
        emits `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`.

    Global context:
        Guarantees identical formatting between live runs, unit tests, and the
        preregistered specification in `reports/preregistration.md`.
    """
    messages = [{"role": "user", "content": user_prompt}]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return str(rendered)


def resolve_suppressed_eos_ids(
    tokenizer: PreTrainedTokenizerBase,
    model_config: Any,
    generation_config: Any | None = None,
) -> set[int]:
    """Collect every end-of-sequence / end-of-turn token ID that must be suppressed.

    Local explanation:
        Unions tokenizer `eos_token_id`, explicit `<|im_end|>` and
        `<|endoftext|>` lookups, `text_config.eos_token_id`, and any list/int in
        `generation_config.eos_token_id`.

    Global context:
        Addresses Review #1 Issue 4: ensures the model cannot silently exit
        using either `<|im_end|>` (248046) or `<|endoftext|>` (248044).
    """
    eos_ids: set[int] = set()

    def _add_maybe(value: Any) -> None:
        if isinstance(value, int):
            eos_ids.add(value)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                if isinstance(item, int):
                    eos_ids.add(item)

    # Pull from tokenizer properties and explicit Qwen stop token strings.
    _add_maybe(getattr(tokenizer, "eos_token_id", None))
    for token_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(token_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    # Pull from model config (nested `text_config` for multimodal Qwen 3.5) and generation config.
    _add_maybe(getattr(model_config, "eos_token_id", None))
    text_cfg = getattr(model_config, "text_config", None)
    if text_cfg is not None:
        _add_maybe(getattr(text_cfg, "eos_token_id", None))
    if generation_config is not None:
        _add_maybe(getattr(generation_config, "eos_token_id", None))

    return eos_ids


def load_model_and_tokenizer(cfg: RunConfig) -> LoadedModelBundle:
    """Load `Qwen/Qwen3.5-2B` in exact `bfloat16` onto CUDA from the shared local cache.

    Local explanation:
        Loads tokenizer and `Qwen3_5ForConditionalGeneration` with
        `local_files_only=cfg.local_files_only`, transfers weights directly to
        CUDA in `eval()` mode, and inspects true output logit vocabulary size vs.
        tokenizer length.

    Global context:
        Requires GPU execution (`cuda`) per project rules and uses `D:\\AI\\hf_cache`
        so zero redundant downloads occur.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for Qwen/Qwen3.5-2B inference, but torch.cuda.is_available() is False."
        )

    device = torch.device("cuda")
    torch_dtype = resolve_dtype(cfg.dtype)

    # Load Qwen 3.5 fast BPE tokenizer from local HF cache (explicit cache_dir avoids import-order env drift).
    cache_dir = str(cfg.hf_hub_cache)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        cache_dir=cache_dir,
        local_files_only=cfg.local_files_only,
    )

    # Load exact unquantized bfloat16 weights directly onto the RTX 5070 GPU.
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        cfg.model_id,
        dtype=torch_dtype,
        cache_dir=cache_dir,
        local_files_only=cfg.local_files_only,
    )
    model.to(device)
    model.eval()

    # Resolve model output logit dimension vs. actual tokenizer vocabulary size.
    text_cfg = getattr(model.config, "text_config", model.config)
    vocab_size = int(getattr(text_cfg, "vocab_size", len(tokenizer)))
    valid_vocab_size = min(int(len(tokenizer)), vocab_size)

    suppressed_eos_ids = resolve_suppressed_eos_ids(
        tokenizer,
        model.config,
        getattr(model, "generation_config", None),
    )
    special_token_ids = {int(tid) for tid in getattr(tokenizer, "all_special_ids", [])}
    pad_token_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else min(suppressed_eos_ids)
    )

    return LoadedModelBundle(
        model=model,
        tokenizer=tokenizer,
        device=device,
        vocab_size=vocab_size,
        valid_vocab_size=valid_vocab_size,
        suppressed_eos_ids=suppressed_eos_ids,
        special_token_ids=special_token_ids,
        pad_token_id=pad_token_id,
    )
