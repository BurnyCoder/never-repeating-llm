# Preregistration: Open-Ended Never-Repeating Greedy Token Decoding on Qwen 3.5 2B

**Preregistration Date:** 2026-12-13 (Committed and pushed to GitHub **before** any model inference or generation runs)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Repository:** `BurnyCoder/never-repeating-llm`

---

## 1. Study Scope & Experimental Setup (Locked)

This study executes **strictly one model under one decoding setup** across **6 diverse English prompts**:

- **Model:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (Hugging Face revision `15852e8c16360a2fea060d615a32b45270f8a8fc`), loaded locally from `D:\AI\hf_cache` in exact unquantized `torch.bfloat16` on an NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM).
- **Prompt Formatting:** Official `Qwen/Qwen3.5-2B` chat template with `add_generation_prompt=True` and `enable_thinking=False`, yielding the assistant prefix `<|im_start|>assistant\n<think>\n\n</think>\n\n` (direct prose without hidden chain-of-thought).
- **Decoding Algorithm (Generated-Only Never-Repeating Greedy with EOS Suppressed):**
  Let $V$ be the tokenizer vocabulary ($|V| = 248{,}320$), $x = (x_1, \dots, x_m)$ the formatted prompt token IDs, and $\mathcal{E} \subset V$ the set of end-of-sequence / stop token IDs (`<|im_end|>`, `<|endoftext|>`, and any IDs in `model.generation_config.eos_token_id` / `model.config.text_config.eos_token_id`). At each generation step $t = 0, 1, 2, \dots$:
  1. Compute raw next-token logits $z_t = f_\theta(x, y_0, \dots, y_{t-1}) \in \mathbb{R}^{|V|}$ via exact `bfloat16` forward pass with native hybrid cache.
  2. Define the banned set $B_t = \{y_0, y_1, \dots, y_{t-1}\} \cup \mathcal{E}$ (note: prompt tokens $x_1, \dots, x_m$ are **not** banned unless they also appear in $y_{<t}$ or $\mathcal{E}$).
  3. Apply hard masking:
     $$\tilde{z}_t[v] = \begin{cases} -\infty & \text{if } v \in B_t \\ z_t[v] & \text{otherwise} \end{cases}$$
  4. Select deterministically via greedy argmax: $y_t = \arg\max_{v \in V} \tilde{z}_t[v]$.
- **Horizon & Live Stopping Protocol:** No artificial short token cap (`max_new_tokens` defaults to the remaining unbanned vocabulary $|V| - |\mathcal{E}| \approx 248{,}318$). Each prompt streams live to `results/live/<prompt_id>.txt` and `results/checkpoints/<prompt_id>.jsonl`. During generation, we directly read the live output stream, observe when sustained complete gibberish begins, let it run comfortably past that onset (and let at least one prompt continue deeper as a long-horizon probe), and issue a lossless graceful stop signal (`results/live/<prompt_id>.stop`) via `StopFileStoppingCriteria`.
- **Determinism:** Pure greedy decoding (`do_sample=False`, `repetition_penalty=1.0`, no temperature/top-$p$/top-$k$ sampling) is deterministic given hardware + `bfloat16` weights; zero stochastic sampling seeds are involved.

---

## 2. Locked Prompt Suite (`configs/prompts.json`)

All 6 prompts are tested and reported in full (zero cherry-picking or omission):

| Prompt ID | Genre | Exact User Prompt |
| :--- | :--- | :--- |
| `story_lighthouse` | Creative narrative | "Write a detailed short story about a lighthouse keeper during a fierce winter storm." |
| `explain_gravity` | Expository science | "Explain how gravity works, from everyday falling objects to black holes and spacetime." |
| `essay_cities` | Argumentative essay | "Discuss how modern cities can balance rapid population growth with green spaces and public transit." |
| `howto_sourdough` | Procedural guide | "Give a thorough step-by-step guide to baking sourdough bread from scratch at home." |
| `history_printing` | Historical overview | "Describe the invention of the printing press and how it transformed education, science, and society." |
| `dialogue_cafe` | Conversational dialogue | "Write a long conversation between two old friends catching up at a train station cafe after ten years apart." |

---

## 3. Pre-Specified Hypotheses & Falsification Criteria

- **H1 (Early Function-Token Exhaustion & Rapid Strain):** Because Zipfian English function tokens (`" the"`, `","`, `"."`, `" and"`, `" of"`, `" a"`, `" to"`, `" in"`, `"\n"`) occur repeatedly within the first 2–3 sentences of normal prose, noticeable linguistic strain or BPE surface workarounds (`t_strain`) will emerge early—within the first **50 generated tokens**—on at least 5 of 6 prompts.
  - *Falsification criterion for H1:* If the median `t_strain` across the 6 prompts exceeds **75 tokens**, or fewer than 4 of 6 prompts exhibit strain within 50 tokens, H1 is falsified.
- **H2 (BPE Surface-Form Evasion Extends Intelligibility Beyond Pure Word-Uniqueness):** Rather than collapsing immediately after `" the"`, `"."`, and `","` are exhausted, `Qwen/Qwen3.5-2B` will spontaneously exploit BPE vocabulary multiplicity (distinct token IDs for capitalized, spaceless, newline-attached, or subword-split forms such as `"The"` vs. `" the"`, `".\n"` vs. `"."`, or multi-token re-spellings) and lexical/syntactic shifts (synonym substitution, telegraphic style, lists/headings) to remain intelligible past its first blocked high-frequency tokens—specifically achieving a median `t_stops_making_sense` of **at least 40 tokens** (and strictly greater than `t_strain` on all 6 prompts).
  - *Falsification criterion for H2:* If median `t_stops_making_sense < 40` tokens, or if fewer than 4 of 6 prompts display documented BPE/surface workarounds before losing intelligibility, H2 is falsified.
- **H3 (Inevitable Collapse into Sustained Complete Gibberish Within 1,000 Tokens):** Despite Qwen 3.5's 248,320-token vocabulary and BPE workarounds, cumulative exhaustion of grammatical glue tokens and autoregressive exposure bias will drive **all 6 prompts** into sustained complete gibberish (`t_complete_gibberish`) well before **1,000 generated tokens**, with no sustained recovery back to coherent prose afterward.
  - *Falsification criterion for H3:* If **any** prompt remains genuinely intelligible past 1,000 generated tokens without collapsing into sustained complete gibberish, or recovers sustained coherent English prose for $\ge 50$ consecutive tokens after entering complete gibberish, H3 is falsified.
- **H4 (Genre Sensitivity of Breakdown Horizon):** Structured/enumerative or dialogue prompts (`howto_sourdough`, `dialogue_cafe`)—which can shift naturally between distinct short items, ingredients, headings, or speaker utterances—will differ noticeably in breakdown length (`t_stops_making_sense`) from continuous formal/expository prose (`essay_cities`, `history_printing`, `explain_gravity`), producing a range ($\max - \min$) of at least **30 tokens** across the 6 genres.
  - *Falsification criterion for H4:* If all 6 prompts stop making sense within a narrow band of `< 20` tokens across genres, H4 is falsified.

---

## 4. Primary Endpoint & Direct Close-Reading Protocol (No Automated Judge)

Per explicit experimental design, **no automated LLM-as-a-judge and no automated coherence proxy metrics** (no reference-LM perplexity scorer, no CoLA classifier, no embedding-distance heuristic) are used to decide when text stops making sense.

Instead, we evaluate all 6 rollouts via **direct, token-indexed qualitative close reading**, recording four strictly defined milestones in `results/close_reading_annotations.json` with **exact 0-indexed token numbers and verbatim quoted evidence** from each transcript:

1. **`t_strain` (First Noticeable Strain / Workaround):** First token index where a fluent English reader notices unnatural wording, forced synonymy, awkward omission of function words, or an overt BPE workaround (e.g., mid-sentence capitalization `"The"`, missing space, or subword splitting of a banned word), while overall meaning remains clear.
2. **`t_syntax_break` (First Clear Grammatical / Syntactic Breakdown):** First token index where sentence grammar clearly fails (ungrammatical fragments, broken clause syntax, malformed punctuation/spacing, or severed subword joins that cannot be read as standard grammatical English).
3. **`t_stops_making_sense` (Primary Qualitative Endpoint — Stops Making Sense):** First token index from which onward a reader can no longer extract coherent, intelligible meaning connected to an understandable proposition (local phrases collapse into incoherent word salad, disjointed fragments, or unintelligible cross-script/subword strings).
4. **`t_complete_gibberish` (Sustained Complete Gibberish Onset):** First token index marking sustained, wall-to-wall unintelligible gibberish observed live during generation (no intelligible sentences or clauses remaining across subsequent spans), paired with `t_stopped` (total tokens generated before graceful stop).

**Qualitative Guardrails:**
- Every single one of the 6 rollouts is read and annotated in full—no prompt is dropped or replaced after viewing outputs.
- Every milestone index MUST cite the exact token `step`, exact `token_text`, and verbatim surrounding text window so any human reader (including the user inspecting `docs/index.html` or `results/transcripts/*.md`) can independently verify or contest the exact boundary.
- Any unexpected late-stage phenomena discovered while reading (e.g., multilingual code-switching into Chinese/Cyrillic/Arabic, markdown/LaTeX/code switching, Unicode/byte-fallback tokens) will be explicitly labeled as **post-hoc exploratory observations** distinct from pre-specified hypotheses H1–H4.

---

## 5. Descriptive Forward-Pass Observables (Mechanistic Trace Only)

To document the internal mechanics of the decoding constraint without introducing any external judge or coherence proxy, our `LogitsProcessor` records exact per-step values directly from `Qwen/Qwen3.5-2B`'s own raw logit vector $z_t$ (in `float32`):
- `step`, `token_id`, `token_text`, `token_repr`
- `unconstrained_top1_id`, `unconstrained_top1_text`, `was_top1_banned` (boolean)
- `chosen_prob` $= P(y_t \mid x, y_{<t})$ and `chosen_logprob` $= \log P(y_t \mid x, y_{<t})$
- `chosen_rank` (1-based rank of chosen token $y_t$ in unconstrained descending order of $z_t$)
- `banned_prob_mass` $= \sum_{v \in B_t} P(v \mid x, y_{<t})$ (fraction of the model's probability mass blocked at step $t$)
- `eos_prob` $= \sum_{v \in \mathcal{E}} P(v \mid x, y_{<t})$ (how strongly the model wants to stop at step $t$)
- `unique_tokens_so_far` (strict invariant verification: must equal `step + 1` at every step)

---

## 6. Explicit Limitations Acknowledged Upfront

- **Single model & single setup (this phase):** No baseline comparison (e.g., unconstrained greedy), no random-ban control, no `4B` / `Base` / `enable_thinking=True` ablations are run in Phase 1 (per user scope). Therefore, all Phase 1 claims are strictly **descriptive / existence-proof / within-setup** claims about `Qwen/Qwen3.5-2B` (`enable_thinking=False`, generated-only unique greedy, EOS suppressed), NOT universal cross-model guarantees.
- **Single-reader qualitative subjectivity:** Close-reading boundaries (`t_strain`, `t_syntax_break`, `t_stops_making_sense`, `t_complete_gibberish`) carry inherent human-judgment fuzziness of a few tokens; we mitigate this by publishing **complete verbatim transcripts** and an **interactive token-by-token inspector** so any reader can directly inspect every token around each marked boundary.
