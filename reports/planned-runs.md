# Planned Runs Matrix

**Date:** 2026-12-13  
**Current Scope:** **Phase 1 ONLY** — one model (`Qwen/Qwen3.5-2B`) with one decoding setup, evaluated by direct live and post-run close reading (no automated judge or proxy metrics). Phases 2+ are documented below as deferred follow-ups and will not be executed unless explicitly requested later.

---

## Active Run Matrix (Phase 1 — Executed Now)

| Run ID | Status | Model | Precision / Device | Chat / Thinking Mode | Ban Scope | EOS Handling | Decoding Rule | Horizon | Prompt Suite | Evaluation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **R1 (Main)** | **Active** | `Qwen/Qwen3.5-2B` (local cache `D:\AI\hf_cache`, SHA `15852e8c`) | Exact `bfloat16`, 100% CUDA RTX 5070 (8 GB) | Chat template, `enable_thinking=False` | Generated tokens only ($B_t = \{y_0,\dots,y_{t-1}\} \cup \mathcal{E}$) | Suppressed (`<\|im_end\|>`, `<\|endoftext\|>`, config EOS IDs) | Exact greedy `argmax` over unbanned logits | Open-ended (`max_new_tokens` unbounded up to vocab; live-monitored graceful stop after sustained complete gibberish + ≥1 deep-horizon probe) | 6 English prompts (`configs/prompts.json`) | Direct live + post-run close reading (`t_strain`, `t_syntax_break`, `t_stops_making_sense`, `t_complete_gibberish`) + raw forward-pass trace |

---

## Deferred Follow-Up Runs (Not Executed in Phase 1)

| Run ID | Category | How It Differs from R1 | Scientific Purpose |
| :--- | :--- | :--- | :--- |
| **R2** | Baseline | Unconstrained standard greedy (`B_t = \emptyset`, EOS allowed) | Reference baseline for normal fluency vs. greedy repetition loops |
| **R3** | Control | **Size-matched random-ban control:** ban $t$ uniformly random tokens at step $t$ instead of previously generated tokens | Causal control proving breakdown is driven by Zipfian head exhaustion, not vocabulary cardinality shrinkage |
| **R4** | Ablation (Scope) | Prompt + generated ban (exact HF `NoRepeatNGramLogitsProcessor(1)`) | Isolates effect of banning prompt words & chat-template tokens |
| **R5** | Ablation (EOS) | Natural EOS allowed (`<\|im_end\|>` unmasked) | Measures when Qwen 3.5 voluntarily terminates rather than degenerating |
| **R6** | Ablation (BPE) | Case- & whitespace-normalized word-level ban | Causally isolates how many coherent tokens come strictly from BPE surface-form exploits (`" the"` vs. `"The"` vs. `"t"+"he"`) |
| **R7** | Ablation (Window) | Sliding ban window $W \in \{16, 32, 64, 128, 256\}$ | Maps phase transition from coherent prose to collapse as memory horizon grows |
| **R8** | Ablation (Mode) | `Qwen/Qwen3.5-2B` with `enable_thinking=True` | Tests whether `<think>` scratchpad exhausts common tokens before the visible answer begins |
| **R9** | Ablation (Base) | `Qwen/Qwen3.5-2B-Base` (raw continuation, no chat template) | Isolates RLHF/instruction-tuning effects on vocabulary evasion & formatting shifts |
| **R10** | Scale / Precision | `Qwen/Qwen3.5-0.8B` (BF16) and `Qwen/Qwen3.5-4B` (BF16 offload / INT8 / NF4) | Tests model-size scaling and quantization sensitivity of greedy unique-token trajectories |
