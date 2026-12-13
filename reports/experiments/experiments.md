# Experiments Master Index (`never-repeating-llm`)

**Last Updated:** 2026-12-13  
**Author:** Libor "Burny" Burian (Hypercurious Lab)

## Key Terms (Layman & Expert Explanations)
- **Generated-Only Unique-Token Greedy Decoding ($n=1$):**
  - *Layman:* At every step, cross out every piece of text the AI has already written (plus its "stop talking" button) and force it to pick the single most likely piece it hasn't used yet.
  - *Expert:* Hard logit masking $\tilde{z}_t[v] = -\infty$ for $v \in B_t = \{y_0,\dots,y_{t-1}\} \cup \mathcal{E} \cup \mathcal{P}$ followed by deterministic argmax $y_t = \arg\max_v \tilde{z}_t[v]$, forcing Heaps' vocabulary exponent $\beta = 1$ ($V(t) = t$).
- **Gated DeltaNet Hybrid Architecture:**
  - *Layman:* Qwen 3.5 2B mixes 18 fast "summary-memory" layers with 6 full "look-back" attention layers so it stays lightweight even across thousands of tokens.
  - *Expert:* 24-layer backbone (`hidden_size=2048`) repeating $6 \times [3 \times \text{Gated DeltaNet} + 1 \times \text{GQA Full Attention}]$, 2.27B total parameters, 248,320 padded vocabulary (248,077 valid tokenizer tokens).
- **Direct Close-Reading Milestones (`t_strain`, `t_syntax`, `t_nonsense`, `t_gibberish`):**
  - *Layman:* Reading the actual generated outputs token-by-token ourselves (with zero automated AI judges) to mark exactly when wording first feels weird, when grammar breaks, when meaning stops, and when wall-to-wall gibberish starts.
  - *Expert:* Verbatim-cited 0-indexed token boundaries stored in `results/close_reading_annotations.json` alongside raw model forward-pass observables (`chosen_prob`, `chosen_rank`, `generated_banned_prob_mass`, `eos_prob`).

## Completed Experiments Table

| Experiment | Model & Architecture | Precision / Device | Decoding Objective | Prompts Executed | Total Unique Tokens | Median `t_nonsense` | Key Finding |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| [Exp 01](exp01_qwen35_2b_unique_greedy/experiment.md) | `Qwen/Qwen3.5-2B` (2.27B, 18 Gated DeltaNet + 6 GQA, 248k BPE) | Exact `bfloat16` on RTX 5070 (4.43 GB VRAM) | Generated-only unique greedy (`enable_thinking=False`, EOS suppressed, open-ended) | 4 (1 preregistered + 3 user exploratory) | **9,452** (100% unique, 0 special tokens) | **311.0** (range 71–336) | Prose holds 71–336 tokens; **H3 falsified** via multi-thousand-token encyclopedic attractors, BPE/Chinese/CamelCase workarounds, and a 62-token meta-English recovery after syllabic gibberish at step 3,226. |

## Deferred Future Experiments
See [`../planned-runs.md`](../planned-runs.md) for deferred Runs R2–R10 (unconstrained greedy baseline, size-matched random-ban control, prompt-inclusive ban, natural EOS, case/word-normalized BPE ablation, sliding window, thinking mode, Base model, and 0.8B/4B scaling).
