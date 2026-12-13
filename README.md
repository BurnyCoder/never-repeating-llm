# Never-Repeating LLM: Open-Ended Unique-Token Greedy Decoding on Qwen 3.5 2B

> **Status:** Preregistered (pre-inference). Experimental results, close-reading transcripts, visualizations, interactive explorer, and compiled paper will be populated after live generation completes.

## Overview

What happens if an autoregressive language model is **never allowed to emit the same token twice**?

In this study, we take **[`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B)** (2.27B parameters, 24-layer 3:1 hybrid Gated DeltaNet + Gated Attention architecture, 248,320-token multilingual BPE vocabulary) in exact unquantized `bfloat16`, and at every generation step mask all previously **generated** token IDs (plus EOS stop tokens) to $-\infty$, then deterministically pick the single highest-probability (`argmax`) remaining token. We let generation run **open-ended** (no arbitrary short cutoff), streaming every token live so we directly observe—by reading the actual outputs ourselves, with **no automated judge or proxy coherence metrics**—how long the model keeps making sense, what workarounds it invents, and when it devolves into complete gibberish.

### Motivation (Layman & Expert)
- **In plain terms:** Human writing reuses tiny glue words like *"the"*, *"and"*, *"of"*, commas, and periods constantly. Standard AI models often suffer from the opposite bug—getting stuck repeating the same phrase forever. Here we push the anti-repetition rule to its mathematical extreme: *ban every piece of text the model has already written*, force it to keep talking, and watch in real time how far it gets before language falls apart.
- **In technical terms:** Standard autoregressive language models follow Zipf's rank-frequency law and sublinear Heaps' vocabulary growth ($V(N) = k N^\beta$, $0.4 < \beta < 0.8$; [Mikhaylovskiy, EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.837/)). Generated-only unigram blocking (`no_repeat_ngram_size=1` over generated tokens, EOS suppressed) forces linear type growth ($\beta = 1, V(t) = t$). Because modern BPE vocabularies contain multiple surface realizations of common words (`" the"`, `"The"`, `"the"`, `"t"+"he"`) and 201 languages, we empirically trace how far a 248k-vocab hybrid linear-attention model can stretch intelligibility before grammatical, semantic, and complete-gibberish collapse.

---

## Methodology (Locked in [`reports/preregistration.md`](reports/preregistration.md))

- **Model:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (SHA `15852e8c16360a2fea060d615a32b45270f8a8fc`), exact `bfloat16` on NVIDIA RTX 5070 Laptop GPU (8 GB VRAM), loaded from local cache `D:\AI\hf_cache`.
- **Single Active Setup (Phase 1):**
  - Prompt formatting: Official Qwen 3.5 chat template with `enable_thinking=False` (`<|im_start|>assistant\n<think>\n\n</think>\n\n`).
  - Constraint: Generated-only unique-token masking ($B_t = \{y_0, \dots, y_{t-1}\} \cup \mathcal{E}$) using an $O(1)$-per-step GPU boolean mask inside a custom Hugging Face `LogitsProcessor`.
  - Selection: Exact deterministic greedy `argmax` (`do_sample=False`, `repetition_penalty=1.0`, `eos_token_id=None`).
  - Horizon: Open-ended (`max_new_tokens` unbounded up to $|V| - |\mathcal{E}|$), with per-token flushed `.jsonl` checkpoints, live readable `.txt` stream, and lossless `StopFileStoppingCriteria`.
- **Evaluation:** Direct live + post-run close reading across 6 diverse English prompts (`configs/prompts.json`) recording four verbatim-cited milestones (`t_strain`, `t_syntax_break`, `t_stops_making_sense`, `t_complete_gibberish`) plus exact raw forward-pass diagnostics (`chosen_prob`, `chosen_rank`, `banned_prob_mass`, `eos_prob`, `was_top1_banned`, `is_special_token`). **Zero automated judges or proxy metrics.**

### Planned Runs Matrix
See [`reports/planned-runs.md`](reports/planned-runs.md) for the active Phase 1 run (`R1`) and deferred follow-up baselines, controls, and ablations (`R2`–`R10`).

---

## Literature Grounding
- **Neural text degeneration & repetition loops:** [Holtzman et al. (2019)](https://arxiv.org/abs/1904.09751), [Welleck et al. (2019)](https://arxiv.org/abs/1908.04319), [Yao et al. (ACL 2025)](https://arxiv.org/abs/2504.14218), [Induction Head Toxicity (2025)](https://arxiv.org/abs/2505.13514).
- **Anti-repetition decoding:** [Paulus et al. (2017)](https://arxiv.org/abs/1705.04304), [Keskar et al. (2019)](https://arxiv.org/abs/1909.05858), [Su et al. (2022)](https://arxiv.org/abs/2202.06417), [Weidmann et al. (2026, DRY)](https://arxiv.org/abs/2608.22761), [Chen & Wang (2026, DRY-C)](https://arxiv.org/abs/2610.24715), Hugging Face [`NoRepeatNGramLogitsProcessor`](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py).
- **Statistical laws & architecture:** [Mikhaylovskiy (EMNLP 2025)](https://aclanthology.org/2025.findings-emnlp.837/), [Random Text & Zipf's Law (2025)](https://arxiv.org/abs/2511.08000), [Gated Delta Networks (Yang et al., 2024)](https://arxiv.org/abs/2412.06464).

---

## Setup & Usage

```powershell
# 1. Copy environment config (points HF_HOME to shared cache)
Copy-Item .env.example .env

# 2. Sync Python 3.12 + CUDA PyTorch + Transformers via uv
$env:UV_CACHE_DIR = "D:\AI\uv_cache"
uv sync --python 3.12

# 3. Run unit tests
uv run pytest -v

# 4. Run live open-ended unique-token generation (one prompt or all)
uv run python scripts/run_experiment.py --prompt-id story_lighthouse

# 5. Regenerate all figures, tables, and interactive explorer from raw results
uv run python scripts/generate_artifacts.py
```

---

## Repository Layout
- `configs/prompts.json` — Locked 6-genre prompt suite.
- `src/never_repeating_llm/` — Modular decoder, model loader, live runner, pipeline wrapper, and visualization generator.
- `tests/` — Unit tests for uniqueness invariants, masking math, stop criteria, and resumption.
- `reports/` — Literature review, SoTA review, preregistration, planned runs, adversarial reviews, experiment logs, and LaTeX/PDF paper.
- `results/` — Raw JSON traces, per-token JSONL checkpoints, verbatim transcripts, and direct close-reading annotations.
- `docs/` — Documentation and interactive GitHub Pages token explorer.

## To-Do List
- [x] Literature review, state-of-the-art review, preregistration, and adversarial review #1
- [ ] Modular core implementation & passing `pytest` suite
- [ ] Live open-ended inference runs across all 6 prompts on `Qwen/Qwen3.5-2B`
- [ ] Direct close reading & milestone annotation (`results/close_reading_annotations.json`)
- [ ] Reproducible figures, interactive GitHub Pages explorer, compiled `reports/paper.pdf`, final audit, and Hugging Face dataset upload
