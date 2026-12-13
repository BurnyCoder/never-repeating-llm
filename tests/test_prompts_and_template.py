"""Tests for prompt suite validation, config loading, and Qwen 3.5 chat template.

Local explanation:
    Validates `configs/prompts.json` integrity, `.env` cache propagation, and
    real `Qwen/Qwen3.5-2B` tokenizer chat-template rendering with
    `enable_thinking=False` directly from the local shared cache (no weights).

Global context:
    Ensures the locked prompt suite and exact Qwen 3.5 assistant prefix match
    `reports/preregistration.md` before launching GPU inference.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from transformers import AutoTokenizer

from never_repeating_llm.config import load_prompts, load_run_config
from never_repeating_llm.model_loader import format_chat_prompt, resolve_suppressed_eos_ids


def test_locked_prompt_suite_integrity() -> None:
    """Verify `configs/prompts.json` loads the 6 preregistered prompts plus exploratory additions."""
    prompts = load_prompts(Path("configs/prompts.json"))
    ids = [p.id for p in prompts]
    preregistered = [
        "story_lighthouse",
        "explain_gravity",
        "essay_cities",
        "howto_sourdough",
        "history_printing",
        "dialogue_cafe",
    ]
    assert ids[:6] == preregistered
    assert len(ids) == len(set(ids))
    single = load_prompts(Path("configs/prompts.json"), prompt_id="explain_gravity")
    assert len(single) == 1 and single[0].id == "explain_gravity"

    with pytest.raises(ValueError, match="Unknown prompt_id"):
        load_prompts(Path("configs/prompts.json"), prompt_id="nonexistent_prompt")


def test_qwen35_2b_local_tokenizer_and_chat_template() -> None:
    """Verify Qwen/Qwen3.5-2B tokenizer loads locally and renders enable_thinking=False prefix."""
    cfg = load_run_config(env_file=".env")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        cache_dir=str(cfg.hf_hub_cache),
        local_files_only=True,
    )

    rendered = format_chat_prompt(
        tokenizer,
        "Explain how gravity works.",
        enable_thinking=False,
    )
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # Verify both <|endoftext|> (248044) and <|im_end|> (248046) are captured as suppressed EOS IDs.
    eos_ids = resolve_suppressed_eos_ids(tokenizer, model_config=object())
    assert 248044 in eos_ids
    assert 248046 in eos_ids
