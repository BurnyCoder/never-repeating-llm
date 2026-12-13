"""Typed configuration and environment loader for never-repeating decoding runs.

Local explanation:
    Defines immutable dataclasses for experiment runs and prompt definitions,
    loads `.env` variables via `python-dotenv`, and normalizes filesystem paths
    for Hugging Face caches, logs, live streams, checkpoints, and final outputs.

Global context:
    Ensures every script and test reads the exact same shared Hugging Face cache
    (`D:\\AI\\hf_cache`) and locked prompt suite (`configs/prompts.json`) defined
    in `reports/preregistration.md`.

References:
    - Python `dataclasses`: https://docs.python.org/3/library/dataclasses.html
    - `python-dotenv`: https://github.com/theskumar/python-dotenv
    - Hugging Face cache env vars: https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class PromptSpec:
    """Single prompt entry from the locked preregistered prompt suite.

    Local explanation:
        Holds the stable identifier, linguistic genre label, human-readable
        title, and exact prompt text sent to the chat template.

    Global context:
        Loaded from `configs/prompts.json` so transcripts, live monitors,
        close-reading annotations, and plots join deterministically on `id`.
    """

    id: str
    genre: str
    title: str
    prompt: str


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a single open-ended unique-token greedy decoding run.

    Local explanation:
        Encapsulates model identity, cache location, precision, thinking flag,
        optional token cap (`None` means open-ended up to remaining vocabulary),
        and all output directory paths.

    Global context:
        Defaults match Phase 1 (`R1`) in `reports/preregistration.md`:
        `Qwen/Qwen3.5-2B`, exact `bfloat16`, `enable_thinking=False`, generated-
        only token ban, EOS suppressed, open-ended horizon.
    """

    model_id: str = "Qwen/Qwen3.5-2B"
    hf_home: Path = Path(r"D:\AI\hf_cache")
    hf_hub_cache_override: Path | None = None
    local_files_only: bool = True
    enable_thinking: bool = False
    dtype: str = "bfloat16"
    max_new_tokens: int | None = None
    prompts_path: Path = Path("configs/prompts.json")
    results_dir: Path = Path("results")
    logs_dir: Path = Path("logs")
    live_flush_every: int = 1

    @property
    def hf_hub_cache(self) -> Path:
        """Explicit Hugging Face hub cache path passed to `from_pretrained(cache_dir=...)`."""
        return self.hf_hub_cache_override or (self.hf_home / "hub")

    @property
    def checkpoints_dir(self) -> Path:
        """Directory holding per-token flushed JSONL checkpoints for resumability."""
        return self.results_dir / "checkpoints"

    @property
    def live_dir(self) -> Path:
        """Directory holding live readable text streams and graceful `.stop` flags."""
        return self.results_dir / "live"

    @property
    def transcripts_dir(self) -> Path:
        """Directory holding final token-indexed Markdown transcripts for close reading."""
        return self.results_dir / "transcripts"

    @property
    def consolidated_results_path(self) -> Path:
        """Path to the single consolidated raw JSON file read by `generate_artifacts.py`."""
        return self.results_dir / "qwen3_5_2b_unique_greedy.json"

    @property
    def live_status_path(self) -> Path:
        """Path to the lightweight live dashboard JSON polled by `web/live.html`."""
        return self.results_dir / "live_status.json"


def _parse_bool(raw: str | None, default: bool) -> bool:
    """Parse common truthy/falsy `.env` strings with a safe fallback."""
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_run_config(
    env_file: Path | str | None = ".env",
    *,
    model_id: str | None = None,
    max_new_tokens: int | None = None,
    prompts_path: Path | None = None,
    results_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> RunConfig:
    """Load `.env`, propagate `HF_HOME`/`HF_HUB_CACHE` into `os.environ`, and return `RunConfig`.

    Local explanation:
        Reads `.env` without overriding explicit process environment variables,
        sets Hugging Face cache paths before `transformers` initializes, and
        applies optional CLI overrides cleanly.

    Global context:
        Prevents accidental model downloads onto `C:` by locking cache reads to
        the shared `D:\\AI\\hf_cache` volume configured in `.env`.
    """
    # Load `.env` if present while letting shell-level env vars win (`override=False`).
    if env_file is not None and Path(env_file).exists():
        load_dotenv(dotenv_path=env_file, override=False)

    # Resolve cache directory and mirror it into standard Hugging Face env vars.
    hf_home = Path(os.environ.get("HF_HOME", r"D:\AI\hf_cache"))
    hf_hub_raw = os.environ.get("HF_HUB_CACHE")
    hf_hub_cache = Path(hf_hub_raw) if hf_hub_raw else (hf_home / "hub")
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_hub_cache)

    # Construct the immutable configuration with optional CLI overrides.
    return RunConfig(
        model_id=model_id or os.environ.get("MODEL_ID", "Qwen/Qwen3.5-2B"),
        hf_home=hf_home,
        hf_hub_cache_override=hf_hub_cache,
        local_files_only=_parse_bool(os.environ.get("LOCAL_FILES_ONLY"), default=True),
        enable_thinking=_parse_bool(os.environ.get("ENABLE_THINKING"), default=False),
        max_new_tokens=max_new_tokens,
        prompts_path=prompts_path or Path("configs/prompts.json"),
        results_dir=results_dir or Path("results"),
        logs_dir=logs_dir or Path("logs"),
    )


def load_prompts(prompts_path: Path, prompt_id: str | None = None) -> list[PromptSpec]:
    """Load and validate the locked prompt suite from JSON, optionally filtering to one ID.

    Local explanation:
        Reads `configs/prompts.json`, checks required keys and unique IDs, and
        returns either all prompts or the single requested `prompt_id`.

    Global context:
        Enforces prompt immutability and catches typos in `--prompt-id` before
        spending GPU time loading Qwen 3.5 2B weights.
    """
    # Parse UTF-8 JSON file from disk.
    raw_data = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
    raw_prompts = raw_data.get("prompts", [])
    if not raw_prompts:
        raise ValueError(f"Prompt file {prompts_path} contains no prompts.")

    prompts: list[PromptSpec] = []
    seen_ids: set[str] = set()
    for entry in raw_prompts:
        spec = PromptSpec(
            id=str(entry["id"]),
            genre=str(entry["genre"]),
            title=str(entry["title"]),
            prompt=str(entry["prompt"]),
        )
        if spec.id in seen_ids:
            raise ValueError(f"Duplicate prompt id detected: {spec.id}")
        seen_ids.add(spec.id)
        prompts.append(spec)

    # Optionally narrow down to a single prompt for interactive live runs.
    if prompt_id is not None:
        matched = [p for p in prompts if p.id == prompt_id]
        if not matched:
            valid = ", ".join(p.id for p in prompts)
            raise ValueError(f"Unknown prompt_id '{prompt_id}'. Valid IDs: {valid}")
        return matched

    return prompts
