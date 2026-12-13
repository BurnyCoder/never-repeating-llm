# Methodology & Technical Documentation

**Project:** `never-repeating-llm`  
**Model:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (revision `15852e8c16360a2fea060d615a32b45270f8a8fc`)

## 1. Data & Execution Flow
1. **Configuration (`src/never_repeating_llm/config.py`):** Loads `.env` (`HF_HOME=D:\AI\hf_cache`, `HF_HUB_CACHE=D:\AI\hf_cache\hub`, `MODEL_ID=Qwen/Qwen3.5-2B`, `ENABLE_THINKING=false`) and parses `configs/prompts.json`.
2. **Model Loading (`src/never_repeating_llm/model_loader.py`):** Loads `AutoTokenizer` and `Qwen3_5ForConditionalGeneration` in exact `torch.bfloat16` onto CUDA using explicit `cache_dir` and `local_files_only=True`. Resolves `vocab_size=248,320`, `valid_vocab_size=248,077`, and suppressed EOS IDs `[248044, 248046]`.
3. **Constrained Greedy Decoding (`src/never_repeating_llm/decoder.py`):** At each step $t$, `NeverRepeatGeneratedLogitsProcessor`:
   - Updates a persistent GPU boolean mask `_generated_mask[y_{t-1}] = True` in $O(1)$ time (strictly excluding prompt token positions `< prompt_length`).
   - Casts raw logits $z_t$ to `float32`, verifies finiteness, and computes exact unconstrained softmax probabilities, top-1 token, blocked top-1 flag, `generated_banned_prob_mass`, `eos_prob`, and tie-consistent 1-based `chosen_rank`.
   - Applies $-\infty$ to `_generated_mask | _static_ban_mask` (EOS + unused padding slots `248077..248319`) and returns `masked_scores` to `model.generate(..., do_sample=False)`.
4. **Live Streaming & Lossless Stopping (`src/never_repeating_llm/runner.py`):** Immediately flushes every token to `results/checkpoints/<prompt_id>.jsonl`, logs timestamped per-step diagnostics to `logs/`, refreshes `results/live/<prompt_id>.txt` and `results/live_status.json`, and checks `StopFileStoppingCriteria` (`results/live/<prompt_id>.stop`) after each step.
5. **Reproducible Artifact Pipeline (`scripts/generate_artifacts.py`):** Reads strictly `results/qwen3_5_2b_unique_greedy.json` and `results/close_reading_annotations.json` to regenerate all figures (`figures/*.png`), Markdown/LaTeX tables (`results/tables/*`), LaTeX macros (`results/tables/metrics_macros.tex`), and the interactive GitHub Pages explorer (`docs/index.html`).

## 2. How to Reproduce Everything
```powershell
uv sync --python 3.12
uv run pytest -v
uv run python scripts/consolidate_results.py
uv run python scripts/generate_artifacts.py
Push-Location reports; xelatex -interaction=nonstopmode paper.tex; xelatex -interaction=nonstopmode paper.tex; Pop-Location
```
