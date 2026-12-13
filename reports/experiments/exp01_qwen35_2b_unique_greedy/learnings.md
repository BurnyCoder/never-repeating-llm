# Experiment 01 Learnings (`exp01_qwen35_2b_unique_greedy`)

**Date:** 2026-12-13

## What Worked
- **Exact `bfloat16` + $O(1)$ GPU boolean masking:** Sustained a steady ~7.8–8.5 tok/s across 3,640 unique tokens on an 8 GB RTX 5070 Laptop GPU using pure PyTorch fallback (no fragile Windows CUDA extension builds needed), with 100% uniqueness verified on all 9,452 tokens.
- **Per-token flushed JSONL checkpoints + live `.txt` streams:** Allowed real-time observation of emergent behaviors (`Socket编程`, `donut holes`, `SokechiYoheka...PuuhuQuhuVuChuDuuu`, meta-English self-correction) and survived a mid-run server restart at token 3,640 with zero lost tokens.

## What Surprised Us (Falsified Expectations)
- **Expected H3 (complete gibberish < 1,000 tokens, no recovery) was wrong:** Even after sentence grammar breaks at ~71–336 tokens, `Qwen/Qwen3.5-2B` enters a remarkably low-resistance associative word-list basin where `generated_banned_prob_mass` drops from ~65% back down to ~20–35%!
- **Ellipsis (`'...'`) acts as a universal meta-escape valve:** In BOTH `story_lighthouse` (step 1,125, rank 30) and `describe_pinkie_pie` (step 3,264, rank 22), extreme local exhaustion (`ban=84–98%`) triggered `'...'` → `' wait'` → coherent self-interrupting meta-English!
- **Zero special-token leakage & low EOS pressure:** Even when >85% of probability mass was blocked, `Qwen/Qwen3.5-2B` emitted `0 / 9,452` non-EOS special tokens and never put more than `11.61%` probability mass on suppressed EOS tokens.
