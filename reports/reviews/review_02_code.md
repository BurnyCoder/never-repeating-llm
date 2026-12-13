# Adversarial Review #2: Code, Math & Implementation Audit (Pre-Experiment)

**Review Date:** 2026-12-13  
**Scope:** Independent audit of `src/never_repeating_llm/{__init__,config,decoder,model_loader,runner,pipeline}.py`, `scripts/run_experiment.py`, `web/live.html`, and `tests/` prior to running the full 6-prompt open-ended experiment.

---

## Findings & Fixes Applied

1. **Import-Order Cache Bug (Caught by TDD, Fixed):**
   - *Finding:* Importing `transformers` before `load_dotenv()` caused `huggingface_hub` to freeze `HF_HUB_CACHE` at `C:\Users\Happy\.cache\huggingface\hub`.
   - *Fix:* Added explicit `RunConfig.hf_hub_cache` (honoring `HF_HUB_CACHE` or `HF_HOME/hub`) and passed `cache_dir=str(cfg.hf_hub_cache)` explicitly to every `from_pretrained(...)` call. Verified by `tests/test_prompts_and_template.py`.
2. **Unused Padded Vocab Slots in Qwen 3.5 2B (Caught by GPU Inspection, Handled):**
   - *Finding:* `Qwen/Qwen3.5-2B` has `text_config.vocab_size = 248,320`, whereas `len(tokenizer) = 248,077` (243 unused padding rows at indices `248077..248319`).
   - *Fix:* `NeverRepeatGeneratedLogitsProcessor` statically masks indices `>= valid_vocab_size` to `-inf` alongside suppressed EOS IDs `[248044, 248046]`, ensuring no non-existent padding token ID can ever be sampled during deep-horizon runs.
3. **`transformers` 5.27.1 `GenerationConfig` Deprecation Warning (Caught by Smoke Test, Fixed):**
   - *Finding:* Passing `output_scores=False` and `return_dict_in_generate=False` alongside `generation_config` triggered a deprecation warning.
   - *Fix:* Moved both options directly inside `GenerationConfig(...)`.
4. **Finite-Logit & Unsynced-Length Hardening (Fixed):**
   - *Finding:* Added `torch.isfinite(raw_logits_f32).all()` check before masking so GPU NaN/Inf anomalies fail loudly instead of silently distorting `softmax`, and computed `unsynced = max(0, input_ids.shape[1] - processor._synced_len)` inside `StopFileStoppingCriteria` so idempotent calls remain exact.
5. **Security & Reproducibility Check:**
   - Zero credentials in tracked files (`.env` gitignored; `.env.example` clean).
   - Pure `bfloat16` GPU execution verified (`4.43 GB` VRAM allocated on RTX 5070 Laptop GPU).
   - Verified `20/20` unique tokens and exact bit-for-bit match (`matches_proc=True`) between `model.generate` output IDs and `NeverRepeatGeneratedLogitsProcessor.records`.
   - Verified zero automated judge or proxy coherence code exists anywhere in the repository.

## Verdict
**Passed. Ready to merge PR #2 and launch live open-ended inference on `Qwen/Qwen3.5-2B`.**
