"""Top-level abstracted pipeline orchestrating never-repeating token decoding runs.

Local explanation:
    Provides a single readable CLI and programmatic entry point calling each
    modular phase in sequence: `load_run_config` -> `load_prompts` ->
    `load_model_and_tokenizer` -> `run_single_prompt` -> `consolidate_results`.

Global context:
    Acts as the clean abstracted wrapper recommended by repository architecture
    standards, keeping implementation details encapsulated in submodules.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from never_repeating_llm.config import load_prompts, load_run_config
from never_repeating_llm.model_loader import load_model_and_tokenizer
from never_repeating_llm.runner import consolidate_results, run_single_prompt


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for open-ended never-repeating decoding."""
    parser = argparse.ArgumentParser(
        prog="never-repeating-llm",
        description="Run open-ended generated-only unique-token greedy decoding on Qwen/Qwen3.5-2B.",
    )
    parser.add_argument(
        "--prompt-id",
        type=str,
        default=None,
        help="Optional single prompt ID from configs/prompts.json to run interactively.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Optional token ceiling; omit for open-ended generation bounded only by vocabulary.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing results/checkpoints/<prompt_id>.jsonl file if present.",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip prompts that already have a finalized checkpoint in results/checkpoints/.",
    )
    parser.add_argument(
        "--prompts-path",
        type=Path,
        default=Path("configs/prompts.json"),
        help="Path to the locked JSON prompt suite.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional override for Hugging Face model ID (defaults to .env MODEL_ID).",
    )
    return parser


def run_pipeline(argv: Sequence[str] | None = None) -> list[dict[str, object]]:
    """Execute the complete modular inference pipeline and consolidate artifacts."""
    args = build_arg_parser().parse_args(argv)

    # Phase 1: Load environment configuration and lock Hugging Face cache path.
    cfg = load_run_config(
        model_id=args.model_id,
        max_new_tokens=args.max_new_tokens,
        prompts_path=args.prompts_path,
    )

    # Phase 2: Load full locked prompt suite and optional single-prompt filter.
    all_prompts = load_prompts(cfg.prompts_path)
    target_prompts = load_prompts(cfg.prompts_path, prompt_id=args.prompt_id)

    # Phase 3: Load Qwen/Qwen3.5-2B in exact bfloat16 onto CUDA GPU.
    bundle = load_model_and_tokenizer(cfg)

    # Phase 4: Stream each target prompt live and persist flushed checkpoints.
    summaries: list[dict[str, object]] = []
    for prompt in target_prompts:
        ckpt_path = cfg.checkpoints_dir / f"{prompt.id}.jsonl"
        if args.skip_completed and ckpt_path.exists() and ckpt_path.stat().st_size > 0:
            continue
        summary = run_single_prompt(cfg, bundle, prompt, resume=args.resume)
        summaries.append(summary)
        # Phase 5: Immediately consolidate JSON + verbatim transcripts after every prompt.
        consolidate_results(cfg, all_prompts, bundle.tokenizer)

    if not summaries:
        consolidate_results(cfg, all_prompts, bundle.tokenizer)

    return summaries


def main(argv: Sequence[str] | None = None) -> None:
    """Console entry point invoking `run_pipeline`."""
    run_pipeline(argv)


if __name__ == "__main__":
    main()
