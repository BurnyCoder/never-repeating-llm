# Experiment 01: Open-Ended Never-Repeating Greedy Decoding on Qwen/Qwen3.5-2B

**Date:** 2026-12-13  
**Status:** Completed (4 open-ended rollouts, 9,452 strictly unique tokens)

## Methodology & Hyperparameter Rationale
- **Model:** `Qwen/Qwen3.5-2B` (SHA `15852e8c16360a2fea060d615a32b45270f8a8fc`, local cache `D:\AI\hf_cache`). Chosen so the entire 2.27B model fits natively in exact unquantized `bfloat16` (4.43 GB allocated VRAM) on the 8 GB RTX 5070 Laptop GPU, eliminating quantization-induced argmax divergence.
- **Decoding parameters:** `do_sample=False`, `repetition_penalty=1.0`, `eos_token_id=None`, `enable_thinking=False`, generated-only ban mask $B_t = \{y_0,\dots,y_{t-1}\} \cup \{248044, 248046\} \cup [248077, 248320)$. Pure deterministic greedy selection means zero sampling hyperparameters or seed variance.
- **Horizon:** Open-ended (no short token cutoff), monitored live via `results/live/<prompt_id>.txt` and stopped gracefully via `StopFileStoppingCriteria` (or preserved via flushed `.jsonl` on server restart at step 3,640 of `describe_pinkie_pie`).
- **Evaluation:** Direct qualitative close reading (`results/close_reading_annotations.json`) with zero automated judges or coherence proxy metrics, paired with raw forward-pass observables (`results/qwen3_5_2b_unique_greedy.json`).

## Results Summary (All 4 Executed Rollouts)
- **`story_lighthouse`** (preregistered): 2,299 unique tokens; `t_strain=58`, `t_syntax=204`, `t_nonsense=336`, `t_gibberish=not reached`; 40.9% top-1 blocked; max rank 30 (@1125 `'...'` → `wait stop counting numbers donut holes`).
- **`book_python`** (user exploratory): 2,057 unique tokens; `t_strain=21`, `t_syntax=35`, `t_nonsense=71`, `t_gibberish=not reached`; 47.2% top-1 blocked; max rank 17; Chinese single-word swap `Socket编程` (@281), lowercase concept loop (@383–411), CamelCase compounding (@901+).
- **`lore_mlp`** (user exploratory): 1,456 unique tokens; `t_strain=8`, `t_syntax=146`, `t_nonsense=332`, `t_gibberish=not reached`; 31.6% top-1 blocked; max rank 12; `(FLiM)` → `FLIIM`, converged into the same physics/SI/materials encyclopedic attractors as `story_lighthouse`.
- **`describe_pinkie_pie`** (user exploratory, deep-horizon probe): 3,640 unique tokens; `t_strain=4`, `t_syntax=112`, `t_nonsense=290`, **`t_gibberish=3226`** (`SokechiYoheka...PuuhuQuhuVuChuDuuu`); 46.5% top-1 blocked; max rank 107 (@2669); **62-token spontaneous meta-English recovery (@3264–3325)** referencing `"pink pie description"` before spaceless lowercase concatenation (@3326–3639).

## Artifacts Produced
- Consolidated raw JSON: [`../../../results/qwen3_5_2b_unique_greedy.json`](../../../results/qwen3_5_2b_unique_greedy.json)
- Close-reading annotations: [`../../../results/close_reading_annotations.json`](../../../results/close_reading_annotations.json)
- Verbatim transcripts: [`../../../results/transcripts/`](../../../results/transcripts/)
- Figures & tables: [`../../../figures/`](../../../figures/), [`../../../results/tables/`](../../../results/tables/)
- Interactive web inspector: [`../../../docs/index.html`](../../../docs/index.html)
