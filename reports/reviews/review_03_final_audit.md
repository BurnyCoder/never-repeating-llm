# Adversarial Review #3: Independent Final Audit (Paper, Code, Results, Visuals & Claims)

**Audit Date:** 2026-12-13  
**Scope:** Independent NeurIPS-style end-to-end audit across `src/`, `scripts/`, `tests/`, `results/`, `figures/`, `docs/index.html`, `reports/paper.tex`, `reports/paper.pdf`, `reports/summary.md`, `reports/experiments/*`, and `README.md`.

---

## 1. Scientific Soundness & Methodology Verification
- **Exact implementation fidelity:** Verified `NeverRepeatGeneratedLogitsProcessor` implements exact generated-only unigram masking $B_t = \{y_0,\dots,y_{t-1}\} \cup \mathcal{E} \cup \mathcal{P}$ with deterministic `argmax`, `do_sample=False`, `repetition_penalty=1.0`, `eos_token_id=None`, exact unquantized `bfloat16` weights on GPU (`4.43 GB` VRAM allocated on RTX 5070).
- **Zero reward hacking / zero silent leakage:** Verified via `tests/test_artifacts.py::test_raw_results_invariants` across all **9,452** generated tokens in `results/qwen3_5_2b_unique_greedy.json`:
  - 100% unique token IDs in every run (`story_lighthouse`: 2,299/2,299; `book_python`: 2,057/2,057; `lore_mlp`: 1,456/1,456; `describe_pinkie_pie`: 3,640/3,640).
  - Zero suppressed EOS token emissions (`248044`, `248046`).
  - Zero out-of-tokenizer padding token emissions (`>= 248077`).
  - Zero non-EOS special token emissions (`0 / 9,452`).
  - Zero NaN/Inf probabilities or log-probabilities.
- **No automated judge or proxy metrics:** Verified zero LLM-as-a-judge, reference perplexity model, CoLA classifier, or embedding metric exists anywhere in code or results—all four milestones (`t_strain`, `t_syntax`, `t_nonsense`, `t_gibberish`) come strictly from direct verbatim close reading (`results/close_reading_annotations.json`).

## 2. Claim Strength, Pre/Post-Hoc Honesty & Limitations Audit
- **Pre-specified vs. exploratory distinction:** Paper, summary, README, and `close_reading_annotations.json` explicitly mark `story_lighthouse` as preregistered and `book_python`, `lore_mlp`, `describe_pinkie_pie` as user-requested exploratory prompts, and state clearly that the remaining 5 preregistered prompts and Phase 2+ baselines/controls/ablations (`R2`–`R10`) were deferred per user instruction.
- **Negative result honestly highlighted:** Falsification of preregistered hypothesis **H3** (expected sustained complete gibberish < 1,000 tokens with no recovery) is prominently reported in abstract, paper Section 4.2, poster, X/Twitter card, interactive explorer, and README.
- **No overclaiming:** Claims are appropriately hedged as observational/existence-proof findings for `Qwen/Qwen3.5-2B` under generated-only unique greedy decoding, never universal cross-model guarantees.

## 3. Verbatim Quote, Number & Citation Fact-Check
- **Automated zero-hand-typed-number pipeline:** Verified `scripts/generate_artifacts.py` regenerates all 5 PNGs, `results/tables/summary_table.md`, `summary_table.tex`, `metrics_macros.tex`, and `docs/index.html` from raw JSON in one command, with `reports/paper.tex` pulling counts via `\input{../results/tables/metrics_macros.tex}` and `\input{../results/tables/summary_table.tex}`.
- **Verbatim quote verification against raw JSON:** Independently asserted exact substring presence of `Socket编程`, `wait stop counting numbers donut holes`, `SokechiYohekaMeikekuTeikiKuTaikuSuokuGoekuDaifuJuukuNujuTuusuHuajuLuahuPuuhuQuhuVuChuDuuu`, `wait no I need stop here - let us focus only pink pie description`, `argон`, and `FLIIM` directly inside `results/qwen3_5_2b_unique_greedy.json`.
- **Visual & graph-crime audit:** Visually inspected all 5 PNGs: zero truncated y-axes hiding variation (probability/blocked axes run 0–100%, log rank starts cleanly at $10^0 = 1$), crisp Latin/Cyrillic/CJK glyphs with zero Matplotlib warnings, zero label overlaps.
- **Citation audit:** Every cited paper includes a verified direct arXiv or ACL Anthology URL matching its exact authors/title/year.
- **Rule compliance:** Verified `.env` is gitignored (zero credentials staged), AI statement appears at the bottom of `reports/paper.tex`/`paper.pdf` and is absent from `README.md`, and all 9/9 `pytest` tests pass with zero warnings.

## Verdict
**Approved for final GitHub merge, GitHub Pages publication, and Hugging Face results dataset collection release.**
