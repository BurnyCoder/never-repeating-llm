"""Consolidate per-prompt JSONL checkpoints into canonical JSON and verbatim transcripts.

Local explanation:
    Loads only the `Qwen/Qwen3.5-2B` tokenizer (no GPU model weights), merges
    every completed checkpoint under `results/checkpoints/` into
    `results/qwen3_5_2b_unique_greedy.json`, exports token-indexed transcripts
    under `results/transcripts/`, and prints a concise summary table.

Global context:
    Allows lossless post-hoc consolidation after graceful stops or server
    restarts without reloading 4.5 GB model weights onto the GPU.
"""

from __future__ import annotations

from transformers import AutoTokenizer

from never_repeating_llm.config import load_prompts, load_run_config
from never_repeating_llm.runner import consolidate_results


def main() -> None:
    """Consolidate checkpoints and print descriptive run invariants."""
    cfg = load_run_config()
    prompts = load_prompts(cfg.prompts_path)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        cache_dir=str(cfg.hf_hub_cache),
        local_files_only=cfg.local_files_only,
    )
    data = consolidate_results(cfg, prompts, tokenizer)
    print(f"Consolidated {data['num_prompts_completed']} runs -> {cfg.consolidated_results_path}")
    for run in data["runs"]:
        pct = run["top1_blocked_fraction"] * 100.0
        print(
            f"{run['prompt_id']:22s} | n={run['num_generated_tokens']:4d} | "
            f"uniq={run['uniqueness_verified']} | blk={run['top1_blocked_count']:4d} ({pct:5.1f}%) | "
            f"first_blk={run['first_top1_blocked_step']:2d} | max_rank={run['max_chosen_rank']:5d} | "
            f"max_eos={run['max_eos_prob']:.5f}@{run['peak_eos_step']} | "
            f"special={run['special_tokens_emitted_count']} | stop={run['stop_reason']}"
        )


if __name__ == "__main__":
    main()
