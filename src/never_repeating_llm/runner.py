"""Open-ended streaming runner, checkpoint manager, and transcript exporter.

Local explanation:
    Executes `Qwen/Qwen3.5-2B` with `NeverRepeatGeneratedLogitsProcessor` and
    `StopFileStoppingCriteria`, streams full prompts and tokens in real time to
    both stdout and timestamped files in `logs/`, flushes per-step checkpoints
    to `results/checkpoints/*.jsonl`, maintains live readable `.txt` streams
    and `results/live_status.json`, and builds consolidated JSON + verbatim
    token-indexed Markdown transcripts for direct close reading.

Global context:
    Implements the open-ended, live-monitored execution engine specified in
    `reports/preregistration.md` and `reports/reviews/review_01_preregistration.md`
    (preserving special tokens and full-sequence UTF-8 decoding).

References:
    - HF `GenerationConfig`: https://huggingface.co/docs/transformers/main/en/main_classes/text_generation#transformers.GenerationConfig
    - HF `model.generate`: https://huggingface.co/docs/transformers/main/en/main_classes/text_generation#transformers.GenerationMixin.generate
    - Python `os.replace` atomic write: https://docs.python.org/3/library/os.html#os.replace
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import GenerationConfig, LogitsProcessorList, StoppingCriteriaList

from never_repeating_llm.config import PromptSpec, RunConfig
from never_repeating_llm.decoder import (
    NeverRepeatGeneratedLogitsProcessor,
    StepRecord,
    StopFileStoppingCriteria,
)
from never_repeating_llm.model_loader import LoadedModelBundle, format_chat_prompt


def _utc_now_iso() -> str:
    """Return current UTC timestamp in compact ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    """Return filesystem-safe UTC timestamp for log filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace `path` with UTF-8 `text` so live readers never see partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def load_checkpoint_records(checkpoint_path: Path) -> list[dict[str, Any]]:
    """Read previously flushed per-step JSONL records for lossless resumption."""
    if not checkpoint_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _format_live_view(
    prompt: PromptSpec,
    full_text: str,
    records: list[dict[str, Any]],
    elapsed_sec: float,
    status: str,
    stop_file: Path,
) -> str:
    """Render a concise human-readable live view of an ongoing open-ended rollout."""
    n_tokens = len(records)
    tps = (n_tokens / elapsed_sec) if elapsed_sec > 0 else 0.0
    last = records[-1] if records else None
    blocked_count = sum(1 for r in records if r["was_top1_banned"])
    special_count = sum(1 for r in records if r["is_special_token"])

    header_lines = [
        f"=== LIVE NEVER-REPEATING STREAM | {prompt.id} ({prompt.genre}) ===",
        f"Status: {status} | Updated: {_utc_now_iso()} | Tokens: {n_tokens} | Speed: {tps:.2f} tok/s",
        f"Top-1 blocked so far: {blocked_count}/{n_tokens} | Special tokens emitted: {special_count}",
        f"Stop gracefully by creating: {stop_file}",
    ]
    if last is not None:
        header_lines.append(
            f"Latest [step {last['step']}]: chosen={last['token_repr']} "
            f"(p={last['chosen_prob']:.5f}, rank={last['chosen_rank']}) | "
            f"wanted={repr(last['unconstrained_top1_text'])} "
            f"(banned={last['was_top1_banned']}) | "
            f"gen_banned_mass={last['generated_banned_prob_mass']:.4f} | "
            f"eos_p={last['eos_prob']:.5f}"
        )
    header_lines.append(f"Prompt: {prompt.prompt}")
    header_lines.append("-" * 78)
    header_lines.append(full_text)
    header_lines.append("")
    return "\n".join(header_lines)


def _export_markdown_transcript(
    transcript_path: Path,
    meta: dict[str, Any],
    records: list[dict[str, Any]],
    full_text: str,
) -> None:
    """Write a complete verbatim + token-indexed Markdown transcript for direct close reading."""
    lines: list[str] = [
        f"# Transcript: `{meta['prompt_id']}` — {meta['title']}",
        "",
        f"- **Genre:** `{meta['genre']}`",
        f"- **Model:** `{meta['model_id']}` (`{meta['dtype']}`, `enable_thinking={meta['enable_thinking']}`)",
        f"- **Tokens generated:** `{len(records)}` (unique token IDs: `{len({r['token_id'] for r in records})}`)",
        f"- **Stop reason:** `{meta.get('stop_reason', 'unknown')}`",
        f"- **Elapsed seconds:** `{meta.get('elapsed_seconds', 0.0):.2f}`",
        f"- **Prompt:** {meta['prompt']}",
        "",
        "## Complete Generated Text (Verbatim, `skip_special_tokens=False`)",
        "",
        "```text",
        full_text,
        "```",
        "",
        "## Token-by-Token Trace (0-Indexed)",
        "",
        "| Step | Token ID | Token (`repr`) | Wanted Top-1 | Blocked? | Rank | Chosen Prob | Gen Banned Mass | EOS Prob | Special? |",
        "| ---: | ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for rec in records:
        tok_cell = rec["token_repr"].replace("|", "\\|")
        wanted_cell = repr(rec["unconstrained_top1_text"]).replace("|", "\\|")
        lines.append(
            f"| {rec['step']} | {rec['token_id']} | `{tok_cell}` | `{wanted_cell}` | "
            f"{'YES' if rec['was_top1_banned'] else 'no'} | {rec['chosen_rank']} | "
            f"{rec['chosen_prob']:.5f} | {rec['generated_banned_prob_mass']:.4f} | "
            f"{rec['eos_prob']:.5f} | {'YES' if rec['is_special_token'] else 'no'} |"
        )

    lines.append("")
    _atomic_write_text(transcript_path, "\n".join(lines))


def consolidate_results(cfg: RunConfig, all_prompts: list[PromptSpec], tokenizer: Any) -> dict[str, Any]:
    """Assemble all completed/partial prompt checkpoints into one canonical JSON + transcripts."""
    runs: list[dict[str, Any]] = []
    for prompt in all_prompts:
        meta_path = cfg.checkpoints_dir / f"{prompt.id}.meta.json"
        ckpt_path = cfg.checkpoints_dir / f"{prompt.id}.jsonl"
        if not meta_path.exists() or not ckpt_path.exists():
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records = load_checkpoint_records(ckpt_path)
        generated_ids = [int(r["token_id"]) for r in records]
        unique_ids = len(set(generated_ids))
        if unique_ids != len(generated_ids):
            raise AssertionError(
                f"Uniqueness invariant violated in {ckpt_path}: {unique_ids} != {len(generated_ids)}"
            )

        # Decode full sequence cleanly so multi-byte UTF-8 tokens assemble accurately (Review #1 Issue 5).
        full_text = tokenizer.decode(generated_ids, skip_special_tokens=False) if generated_ids else ""

        # Compute purely descriptive run summary statistics from raw forward-pass observables.
        n_tok = len(records)
        top1_blocked_count = sum(1 for r in records if r["was_top1_banned"])
        first_blocked_step = next((r["step"] for r in records if r["was_top1_banned"]), None)
        special_steps = [r["step"] for r in records if r["is_special_token"]]
        max_rank = max((int(r["chosen_rank"]) for r in records), default=0)
        max_eos_prob = max((float(r["eos_prob"]) for r in records), default=0.0)
        peak_eos_step = (
            max(records, key=lambda r: float(r["eos_prob"]))["step"] if records else None
        )

        run_entry = {
            **meta,
            "num_generated_tokens": n_tok,
            "num_unique_tokens": unique_ids,
            "uniqueness_verified": unique_ids == n_tok,
            "top1_blocked_count": top1_blocked_count,
            "top1_blocked_fraction": (top1_blocked_count / n_tok) if n_tok else 0.0,
            "first_top1_blocked_step": first_blocked_step,
            "special_tokens_emitted_count": len(special_steps),
            "special_tokens_emitted_steps": special_steps,
            "max_chosen_rank": max_rank,
            "max_eos_prob": max_eos_prob,
            "peak_eos_step": peak_eos_step,
            "generated_text": full_text,
            "steps": records,
        }
        runs.append(run_entry)

        # Export matching verbatim Markdown transcript for human close reading.
        _export_markdown_transcript(
            cfg.transcripts_dir / f"{prompt.id}.md",
            meta,
            records,
            full_text,
        )

    payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": _utc_now_iso(),
        "model_id": cfg.model_id,
        "dtype": cfg.dtype,
        "enable_thinking": cfg.enable_thinking,
        "ban_scope": "generated_only",
        "eos_suppressed": True,
        "decoding": "greedy_argmax",
        "num_prompts_completed": len(runs),
        "runs": runs,
    }
    _atomic_write_text(cfg.consolidated_results_path, json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def run_single_prompt(
    cfg: RunConfig,
    bundle: LoadedModelBundle,
    prompt: PromptSpec,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Run open-ended never-repeating greedy decoding for one prompt with live streaming."""
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cfg.live_dir.mkdir(parents=True, exist_ok=True)
    cfg.transcripts_dir.mkdir(parents=True, exist_ok=True)

    # Clear any stale stop-flag file before launching this prompt.
    stop_file = cfg.live_dir / f"{prompt.id}.stop"
    if stop_file.exists():
        stop_file.unlink()

    ckpt_path = cfg.checkpoints_dir / f"{prompt.id}.jsonl"
    meta_path = cfg.checkpoints_dir / f"{prompt.id}.meta.json"
    live_txt_path = cfg.live_dir / f"{prompt.id}.txt"
    log_path = cfg.logs_dir / f"run_{_utc_stamp()}_{prompt.id}.log"

    # Format chat prompt with `enable_thinking=False` and tokenize without adding extra specials.
    formatted_prompt = format_chat_prompt(
        bundle.tokenizer,
        prompt.prompt,
        enable_thinking=cfg.enable_thinking,
    )
    prompt_ids_list: list[int] = bundle.tokenizer.encode(formatted_prompt, add_special_tokens=False)
    prompt_length = len(prompt_ids_list)

    # Load prior checkpoint records if resuming; otherwise start fresh.
    if resume and ckpt_path.exists():
        all_records = load_checkpoint_records(ckpt_path)
        prior_generated_ids = [int(r["token_id"]) for r in all_records]
        ckpt_mode = "a"
    else:
        all_records = []
        prior_generated_ids = []
        ckpt_mode = "w"

    generated_ids_so_far: list[int] = list(prior_generated_ids)
    start_time = time.perf_counter()

    # Build initial input_ids tensor containing prompt + any resumed generated IDs.
    initial_input_ids = torch.tensor(
        [prompt_ids_list + prior_generated_ids],
        dtype=torch.long,
        device=bundle.device,
    )

    # Write static metadata header before generation begins.
    meta: dict[str, Any] = {
        "prompt_id": prompt.id,
        "genre": prompt.genre,
        "title": prompt.title,
        "prompt": prompt.prompt,
        "formatted_prompt": formatted_prompt,
        "prompt_token_count": prompt_length,
        "model_id": cfg.model_id,
        "dtype": cfg.dtype,
        "device_name": torch.cuda.get_device_name(bundle.device),
        "enable_thinking": cfg.enable_thinking,
        "vocab_size": bundle.vocab_size,
        "valid_vocab_size": bundle.valid_vocab_size,
        "suppressed_eos_ids": sorted(bundle.suppressed_eos_ids),
        "started_at_utc": _utc_now_iso(),
        "log_file": str(log_path),
        "resumed_from_step": len(prior_generated_ids),
        "stop_reason": "running",
        "elapsed_seconds": 0.0,
    }
    _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False))

    # Open both the timestamped log file and flushed JSONL checkpoint stream.
    log_handle = log_path.open("w", encoding="utf-8")
    ckpt_handle = ckpt_path.open(ckpt_mode, encoding="utf-8")

    def _log_both(message: str) -> None:
        """Write timestamped lines to both terminal and log file in real time without truncation."""
        log_handle.write(message + "\n")
        log_handle.flush()
        # Use UTF-8 safe write on Windows consoles to avoid cp1252 encoding errors on multilingual tokens.
        sys.stdout.buffer.write((message + "\n").encode("utf-8", errors="replace"))
        sys.stdout.buffer.flush()

    _log_both(f"[{_utc_now_iso()}] START prompt_id={prompt.id} model={cfg.model_id} dtype={cfg.dtype}")
    _log_both(f"GPU: {meta['device_name']} | vocab={bundle.vocab_size} (valid={bundle.valid_vocab_size})")
    _log_both(f"Suppressed EOS IDs: {meta['suppressed_eos_ids']} | Resume step: {len(prior_generated_ids)}")
    _log_both(f"Formatted prompt ({prompt_length} tokens):\n{formatted_prompt}")
    _log_both("--- STREAMING GENERATED TOKENS ---")

    # Pre-bind fast single-token decoder preserving special tokens.
    def _decode_single(tid: int) -> str:
        return bundle.tokenizer.decode([tid], skip_special_tokens=False)

    # Track live streamed decoded prefix so terminal/log shows clean UTF-8 deltas.
    last_decoded_full = (
        bundle.tokenizer.decode(generated_ids_so_far, skip_special_tokens=False)
        if generated_ids_so_far
        else ""
    )

    def _update_live_files(status: str) -> None:
        """Atomically refresh `results/live/<prompt_id>.txt` and `results/live_status.json`."""
        elapsed = time.perf_counter() - start_time
        full_text = (
            bundle.tokenizer.decode(generated_ids_so_far, skip_special_tokens=False)
            if generated_ids_so_far
            else ""
        )
        live_view = _format_live_view(prompt, full_text, all_records, elapsed, status, stop_file)
        _atomic_write_text(live_txt_path, live_view)

        n_tok = len(all_records)
        recent = all_records[-50:]
        status_payload = {
            "updated_at_utc": _utc_now_iso(),
            "status": status,
            "model_id": cfg.model_id,
            "prompt_id": prompt.id,
            "genre": prompt.genre,
            "title": prompt.title,
            "prompt": prompt.prompt,
            "tokens_generated": n_tok,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": round(n_tok / elapsed, 2) if elapsed > 0 else 0.0,
            "top1_blocked_count": sum(1 for r in all_records if r["was_top1_banned"]),
            "special_tokens_emitted": sum(1 for r in all_records if r["is_special_token"]),
            "generated_text": full_text,
            "recent_steps": recent,
        }
        _atomic_write_text(
            cfg.live_status_path,
            json.dumps(status_payload, indent=2, ensure_ascii=False),
        )

    def _on_step(rec: StepRecord) -> None:
        """Persist every token immediately and stream live diagnostics to terminal + files."""
        nonlocal last_decoded_full
        rec_dict = rec.to_dict()
        all_records.append(rec_dict)
        generated_ids_so_far.append(rec.token_id)

        # Flush JSONL line immediately so interruption never loses a single token.
        ckpt_handle.write(json.dumps(rec_dict, ensure_ascii=False) + "\n")
        ckpt_handle.flush()

        # Stream exact token text to log and terminal in real time.
        log_handle.write(
            f"[t={rec.step:04d} id={rec.token_id:6d} r={rec.chosen_rank:5d} "
            f"p={rec.chosen_prob:.5f} ban={rec.generated_banned_prob_mass:.4f} "
            f"eos={rec.eos_prob:.5f} blk={'Y' if rec.was_top1_banned else 'N'}] "
            f"{rec.token_repr} (wanted={repr(rec.unconstrained_top1_text)})\n"
        )
        log_handle.flush()

        # Refresh human-readable live file & dashboard periodically (every step up to 25, then every 10).
        if rec.step < 25 or (rec.step + 1) % 10 == 0:
            new_full = bundle.tokenizer.decode(generated_ids_so_far, skip_special_tokens=False)
            delta = new_full[len(last_decoded_full) :]
            if delta:
                sys.stdout.buffer.write(delta.encode("utf-8", errors="replace"))
                sys.stdout.buffer.flush()
            last_decoded_full = new_full
            _update_live_files("running")

    # Instantiate O(1) GPU logits processor and graceful stop-file criteria.
    processor = NeverRepeatGeneratedLogitsProcessor(
        prompt_length=prompt_length,
        vocab_size=bundle.vocab_size,
        valid_vocab_size=bundle.valid_vocab_size,
        suppressed_eos_ids=bundle.suppressed_eos_ids,
        special_token_ids=bundle.special_token_ids,
        token_decoder=_decode_single,
        initial_generated_ids=prior_generated_ids,
        on_step=_on_step,
    )
    stop_criteria = StopFileStoppingCriteria(stop_file=stop_file, processor=processor)

    # Determine open-ended token ceiling (full remaining unbanned vocab, bounded by context window).
    text_cfg = getattr(bundle.model.config, "text_config", bundle.model.config)
    max_pos = int(getattr(text_cfg, "max_position_embeddings", 262144))
    max_by_context = max(1, max_pos - int(initial_input_ids.shape[1]) - 1)
    max_by_vocab = max(1, processor.remaining_valid_tokens())
    unbounded_cap = min(max_by_context, max_by_vocab)
    effective_max_new_tokens = (
        min(cfg.max_new_tokens, unbounded_cap)
        if cfg.max_new_tokens is not None
        else unbounded_cap
    )

    # Construct explicit clean GenerationConfig with zero sampling / penalty / EOS leakage (Review #1 Issue 4).
    gen_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=effective_max_new_tokens,
        eos_token_id=None,
        pad_token_id=bundle.pad_token_id,
        repetition_penalty=1.0,
        use_cache=True,
        output_scores=False,
        return_dict_in_generate=False,
    )

    _update_live_files("running")
    stop_reason = "max_new_tokens_reached"

    try:
        with torch.inference_mode():
            bundle.model.generate(
                input_ids=initial_input_ids,
                attention_mask=torch.ones_like(initial_input_ids),
                generation_config=gen_config,
                logits_processor=LogitsProcessorList([processor]),
                stopping_criteria=StoppingCriteriaList([stop_criteria]),
            )
        if stop_criteria.stop_reason is not None:
            stop_reason = stop_criteria.stop_reason
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
    finally:
        # Flush final delta and write final metadata & live snapshots cleanly.
        elapsed = time.perf_counter() - start_time
        final_full = (
            bundle.tokenizer.decode(generated_ids_so_far, skip_special_tokens=False)
            if generated_ids_so_far
            else ""
        )
        tail_delta = final_full[len(last_decoded_full) :]
        if tail_delta:
            sys.stdout.buffer.write(tail_delta.encode("utf-8", errors="replace"))
            sys.stdout.buffer.flush()

        meta["finished_at_utc"] = _utc_now_iso()
        meta["stop_reason"] = stop_reason
        meta["elapsed_seconds"] = round(elapsed, 3)
        _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False))
        _update_live_files(f"stopped:{stop_reason}")

        _log_both("")
        _log_both("--- END STREAM ---")
        _log_both(
            f"[{_utc_now_iso()}] DONE prompt_id={prompt.id} tokens={len(all_records)} "
            f"unique={len(set(generated_ids_so_far))} stop_reason={stop_reason} elapsed={elapsed:.2f}s"
        )
        _log_both(f"COMPLETE VERBATIM OUTPUT:\n{final_full}")

        ckpt_handle.close()
        log_handle.close()

        # Remove consumed stop-flag file cleanly.
        if stop_file.exists():
            stop_file.unlink()

    return {
        "prompt_id": prompt.id,
        "tokens_generated": len(all_records),
        "unique_tokens": len(set(generated_ids_so_far)),
        "stop_reason": stop_reason,
        "elapsed_seconds": round(elapsed, 3),
        "live_txt": str(live_txt_path),
        "log_file": str(log_path),
    }
