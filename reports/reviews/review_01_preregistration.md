# Adversarial Review #1: Preregistration & Pre-Inference Methodology (NeurIPS-Style)

**Review Date:** 2026-12-13  
**Scope:** Independent adversarial review of `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, and `configs/prompts.json` prior to code execution and inference.

---

## Summary of Proposed Study
The study proposes a deterministic, open-ended inference experiment on `Qwen/Qwen3.5-2B` (`bfloat16`, `enable_thinking=False`) enforcing generated-only token uniqueness (`no_repeat_ngram_size=1` over generated tokens only, with EOS suppressed) across 6 English prompts spanning distinct genres, evaluated solely via direct live and post-run qualitative close reading without automated judges or coherence proxy metrics.

---

## Critical Strengths
1. **Clean mathematical specification:** Isolating generated-only tokens (avoiding prompt-token contamination) and suppressing EOS tokens avoids the two most common methodological confounders in `no_repeat_ngram_size=1` experiments (accidental prompt banning and silent early termination).
2. **Exact unquantized precision (`bfloat16`):** Choosing `Qwen/Qwen3.5-2B` so the full model fits unquantized on the 8 GB RTX 5070 avoids quantization-induced argmax flips in chaotic autoregressive rollouts.
3. **Open-ended horizon with live stopping:** Eliminates arbitrary short truncation bias (e.g., cutting off at 256 tokens before observing whether late-stage multilingual or symbol transitions occur).
4. **Falsifiable hypotheses:** H1–H4 include explicit quantitative thresholds and falsification criteria committed prior to running the model.

---

## Weaknesses, Potential Confounders & Required Safeguards

### Issue 1 (Major): Hidden Special Tokens in `tokenizer.decode(..., skip_special_tokens=True)`
- **Problem:** Qwen 3.5's 248,320-token vocabulary includes non-EOS special tokens (`<|im_start|>`, `<|vision_start|>`, `<|image_pad|>`, `<|video_pad|>`, `<think>`, `</think>`, tool-call tags). Once English function words are banned, the model may assign high probability to special/control tokens. If transcripts decode with `skip_special_tokens=True`, those emitted tokens would become **invisible** to the reader, hiding a critical breakdown mode!
- **Required Fix:**
  1. Decode transcripts with `skip_special_tokens=False` (and display exact `repr(token_text)` in token-indexed transcripts and the interactive UI).
  2. Record an explicit boolean `is_special_token` per step in the raw JSON trace so special-token escapes are transparently visible.

### Issue 2 (Major): Single-Setup Scope Limits Causal Attribution
- **Problem:** Because Phase 1 intentionally runs only one model and one setup (no unconstrained greedy baseline, no size-matched random-ban control, no word-normalized BPE ablation), Phase 1 **cannot** causally separate (a) vocabulary-size shrinkage from Zipfian head exhaustion, or (b) BPE subword exploitation from genuine lexical flexibility.
- **Required Fix:** Keep all claims in Phase 1 strictly scoped as **descriptive / within-setup observational claims** about `Qwen/Qwen3.5-2B` under generated-only unique greedy decoding. Never claim causal proof across models or ablations until deferred runs R2–R10 in `reports/planned-runs.md` are executed.

### Issue 3 (Moderate): Single-Reader Qualitative Boundary Fuzziness
- **Problem:** Direct close reading without automated proxies is faithful to the study goal, but exact token indices (`t_strain`, `t_syntax_break`, `t_stops_making_sense`, `t_complete_gibberish`) can legitimately vary by ±5–15 tokens between reasonable readers.
- **Required Fix:**
  1. Never treat milestone numbers as exact physical constants; present them alongside **complete verbatim transcripts** and explicit quoted evidence windows so any reader can inspect the exact transition themselves.
  2. Clearly distinguish pre-specified hypotheses (H1–H4) from post-hoc exploratory discoveries observed while reading.

### Issue 4 (Moderate): Potential `transformers` Default `GenerationConfig` Leakage
- **Problem:** Many Hugging Face checkpoints ship a `generation_config.json` (or model default) containing non-greedy defaults (`temperature=0.7`, `top_p=0.8`, `top_k=20`, `presence_penalty`, `repetition_penalty`, or `eos_token_id=[248044, ...]`). If `model.generate()` inherits any of these, the decoding rule will silently deviate from exact greedy argmax!
- **Required Fix:** Construct a clean explicit `GenerationConfig(do_sample=False, max_new_tokens=..., eos_token_id=None, pad_token_id=..., repetition_penalty=1.0)` with zero sampling parameters, and assert inside unit tests that `scores` received by `NeverRepeatGeneratedLogitsProcessor` are raw unmodified logits.

### Issue 5 (Minor): Byte-Level BPE Multi-Token UTF-8 Sequences
- **Problem:** Deep into vocabulary exhaustion, Qwen 3.5's byte-level BPE tokenizer may emit lone UTF-8 continuation bytes (`\x80`–`\xff`) that decode individually to replacement characters (`\ufffd`) when decoded token-by-token, even if two consecutive tokens combine into a valid Unicode character.
- **Required Fix:** Store BOTH per-token decoded `token_text` (`decode([tid], skip_special_tokens=False)`) AND incremental full-sequence decoded text (`decode(all_ids, skip_special_tokens=False)`) so multi-byte UTF-8 characters are rendered accurately in transcripts and live streams.

---

## Citation & Factual Accuracy Audit (Pre-Inference)
- Checked all arXiv IDs and ACL Anthology URLs in `reports/literature-review.md` and `reports/state-of-the-art-review.md`:
  - `1904.09751` (Holtzman et al., 2019), `1908.04319` (Welleck et al., 2019), `1909.05858` (Keskar et al., 2019), `1705.04304` (Paulus et al., 2017), `2202.06417` (Su et al., 2022), `2412.06464` (Yang et al., 2024), `2504.14218` (Yao et al., ACL 2025), `2505.13514` (Induction Head Toxicity, 2025), `2511.08000` (Random Text & Zipf's Law, 2025), `2608.22761` (DRY, 2026), `2610.24715` (DRY-C, 2026), `2025.findings-emnlp.837` (Mikhaylovskiy, EMNLP 2025).
- Checked `Qwen/Qwen3.5-2B` exact parameters against Hugging Face metadata (`2,274,069,824` total params, 24 layers = 18 Gated DeltaNet + 6 GQA full attention, `vocab_size=248,320`, `hidden_size=2048`, SHA `15852e8c16360a2fea060d615a32b45270f8a8fc`). Zero discrepancies.

---

## Verdict
**Accept with minor methodological safeguards (Issues 1, 4, 5 integrated directly into `src/never_repeating_llm/` before running inference).**
