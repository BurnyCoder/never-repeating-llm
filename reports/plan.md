# Research & Execution Plan

**Project:** Never-Repeating Token Decoding on Qwen 3.5 2B (`never-repeating-llm`)  
**Last Updated:** 2026-12-13

## Objective
Run one model (`Qwen/Qwen3.5-2B` in exact `bfloat16` from `D:\AI\hf_cache` on RTX 5070 GPU) under one setup (`enable_thinking=False`, generated-only unique-token greedy decoding, EOS suppressed, open-ended horizon), stream outputs live so we directly observe in real time when each prompt devolves into complete gibberish, and document the findings with complete scientific rigor and zero automated judges or proxy metrics.

## Execution Phases
1. **Environment & Repo Setup:** `uv init`, local `.venv` (Python 3.12 + PyTorch CUDA 12.8 + `transformers>=5`), `.env` pointing `HF_HOME=D:\AI\hf_cache`, GitHub repo `BurnyCoder/never-repeating-llm`.
2. **Pre-Inference Research & Preregistration:** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `configs/prompts.json`, adversarial review `reports/reviews/review_01_preregistration.md`, initial `README.md` — pushed to GitHub via PR before any model inference.
3. **Modular TDD Implementation:** `src/never_repeating_llm/{config,decoder,model_loader,runner,pipeline,visualize}.py`, `scripts/{run_experiment,generate_artifacts}.py`, `web/live.html`, and `tests/` covering uniqueness invariants, prompt-token exemption, EOS suppression, exact unconstrained rank/prob math, `StopFileStoppingCriteria`, and lossless `--resume`. Adversarial code review `reports/reviews/review_02_code.md` — pushed via PR.
4. **Live Open-Ended Generation:** Run all 6 prompts on `Qwen/Qwen3.5-2B` (BF16, GPU), reading `results/live/<prompt_id>.txt` live during generation to observe complete gibberish unfold in real time, gracefully stopping after sustained complete gibberish (with at least one deep-horizon probe).
5. **Direct Close Reading:** Read every complete rollout in `results/transcripts/*.md` and record exact milestone token indices (`t_strain`, `t_syntax_break`, `t_stops_making_sense`, `t_complete_gibberish`, `t_stopped`) and verbatim quotes in `results/close_reading_annotations.json`.
6. **Reproducible Artifacts, Paper & Publishing:** Run `scripts/generate_artifacts.py` to produce all figures (architecture, breakdown milestones, raw forward-pass dynamics, X/Twitter visual, NeurIPS poster), tables, and GitHub Pages interactive token explorer (`docs/index.html`); compile `reports/paper.pdf`; write `reports/summary.md`, `reports/experiments/*`, `docs/*`, updated `README.md`; conduct independent final audit (`reports/reviews/review_03_final_audit.md`); push all PRs, enable GitHub Pages, and upload results dataset to a Hugging Face collection.
