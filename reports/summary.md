# Executive Summary: Never-Repeating Token Decoding on Qwen 3.5 2B

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-13  
**Full Paper:** [`paper.pdf`](paper.pdf) | **Interactive Explorer:** [`docs/index.html`](../docs/index.html)

---

## Core Question
When `Qwen/Qwen3.5-2B` (exact unquantized `bfloat16`, `enable_thinking=False`) is forced at every step to pick the **single most probable token it has never generated before** (generated-only unigram ban, EOS suppressed, open-ended horizon), how long does it keep making sense — and what happens when we read its outputs live with **no automated judge or proxy coherence metrics**?

## Headline Results (4 Open-Ended Rollouts, 9,452 Strictly Unique Tokens)

| Prompt (`id`) | Origin | Unique Tokens | 1st Blocked | `t_strain` | `t_syntax` | `t_nonsense` | `t_gibberish` | Top-1 Blocked | Max Rank | Mean Ban Mass | Peak EOS Prob | Special Toks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `story_lighthouse` | preregistered | 2,299 | 24 | 58 | 204 | **336** | Not reached | 941 (40.9%) | 30 | 36.3% | 0.78% (@1126) | 0 |
| `book_python` | user_exploratory | 2,057 | 21 | 21 | 35 | **71** | Not reached | 971 (47.2%) | 17 | 41.4% | 11.40% (@410) | 0 |
| `lore_mlp` | user_exploratory | 1,456 | 8 | 8 | 146 | **332** | Not reached | 460 (31.6%) | 12 | 28.6% | 11.61% (@98) | 0 |
| `describe_pinkie_pie` | user_exploratory | 3,640 | 4 | 4 | 112 | **290** | 3226 | 1,694 (46.5%) | 107 | 40.4% | 10.92% (@3284) | 0 |
| **Aggregate (4 runs)** | 1 prereg. + 3 explor. | **9,452** | med 14.5 | med 14.5 | med 129.0 | **med 311.0** | 1/4 (@3226) | 4,066 (43.0%) | max 107 | avg 36.7% | max 11.61% | 0 |

## Key Positive & Negative Findings
1. **Coherent prose lasts 71–336 unique tokens (median 311.0):** Formatting-heavy Markdown outlines (`book_python`) collapse rapidly (`t_syntax=35`, `t_nonsense=71`) once `.`, `**`, and `\n` are spent, while continuous prose survives 290–336 tokens by stripping commas, articles, and prepositions (supporting **H1**, **H2**, **H4**).
2. **Hypothesis H3 was decisively falsified:** None of the four runs entered sustained wall-to-wall random gibberish before 1,000 tokens. Instead, `Qwen/Qwen3.5-2B` escaped into low-resistance **associative encyclopedic attractors** (virtues, SI units, physics, fracture, surnames) where banned probability mass dropped sharply from ~65% back to ~20–35%.
3. **Six spontaneous BPE evasion tricks observed verbatim:**
   - Single-word Chinese swap (`Socket编程` at `book_python` step 281 when `' Programming'` was banned).
   - Lowercase verbatim concept loop (`Canary Releases...` repeated in lowercase at steps 383–411).
   - CamelCase compounding (`SupportVectorMachine`, `FloydWarshallBellFordEdmondsMinCostMaximumMatching`) and spaceless lowercase gluing (`booksdocumentaryfilmsseries...`).
   - Mixed Cyrillic + pseudo-Romance element suffixes (`argон`, `gallum indiam ferrua ferri ferro`) when `'-ium'` was banned.
   - Banned `"'t"` hijack (`story_lighthouse` step 1,131): `... wait stop counting numbers don` + `ut` → `donut holes` → astrophysics!
   - **Spontaneous meta-English self-correction after pure syllabic gibberish (`describe_pinkie_pie` steps 3,226–3,325):** After Japanese surnames devolved into pure phonetic gibberish (`SokechiYoheka...PuuhuQuhuVuChuDuuu`), step 3,264 emitted `'...'` and launched a **62-token coherent self-correction** diagnosing its own `"math formulas phonetic spellouts nonsense sequences"` and trying to return to `"pink pie description"` (avoiding banned `'ie'` from step 2!).
4. **Zero special-token leakage & low EOS desire:** Across 9,452 tokens, `0` non-EOS special tokens were emitted and suppressed EOS probability never exceeded `11.61%`.
