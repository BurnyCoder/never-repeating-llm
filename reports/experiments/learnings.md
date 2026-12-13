# Master Learnings Log (`never-repeating-llm`)

**Last Updated:** 2026-12-13

## 1. Learnings from Literature & State-of-the-Art Review
- **Extreme dual of the Repeat Curse:** While prior work (Holtzman et al., 2019; Welleck et al., 2019; Yao et al., ACL 2025; DRY 2026) battles excess verbatim loops, strict unigram banning ($n=1$) forces Heaps' exponent $\beta = 1$ and exposes how deeply LLMs rely on BPE multiplicity and associative lexical manifolds.
- **Upstream `NoRepeatNGramLogitsProcessor(1)` subtlety:** Hugging Face's built-in processor bans prompt tokens on decoder-only causal LMs and rebuilds Python dictionaries every step ($O(t)$ per step). Writing our own persistent $O(1)$ GPU boolean-mask `NeverRepeatGeneratedLogitsProcessor` isolated generated-only tokens and scaled cleanly to 3,640+ tokens at ~8 tok/s with zero memory growth.

## 2. Engineering & Methodological Issues Encountered and Resolved
1. **Hugging Face `HF_HUB_CACHE` import-order caching (caught by TDD):**
   - *Issue:* Importing `transformers` before calling `load_dotenv()` caused `huggingface_hub` to freeze `HF_HUB_CACHE` at `C:\Users\Happy\.cache\huggingface\hub` instead of `D:\AI\hf_cache\hub`.
   - *Fix:* Added explicit `RunConfig.hf_hub_cache` and passed `cache_dir=str(cfg.hf_hub_cache)` directly to every `from_pretrained(...)` call.
2. **Unused padded vocab rows in `Qwen/Qwen3.5-2B` (caught by GPU inspection):**
   - *Issue:* `text_config.vocab_size = 248,320`, while `len(tokenizer) = 248,077` (243 unused padding rows).
   - *Fix:* Statically pre-masked indices `[248077, 248320)` alongside suppressed EOS IDs `[248044, 248046]`.
3. **Server restart mid-rollout during 3,640-token run (`describe_pinkie_pie`):**
   - *Issue:* Server restarted at token 3,640 of `describe_pinkie_pie` and temporarily disconnected `D:`.
   - *Why zero data was lost:* Because every single token was flushed immediately to `results/checkpoints/*.jsonl` on `C:`, all 3,640 tokens (plus all earlier runs = 9,452 tokens total) survived completely intact and consolidated losslessly once `D:` reconnected.
4. **Matplotlib CJK / math glyph rendering & chart overlap (caught by visual debugging):**
   - *Issue:* `DejaVu Sans` rendered Chinese `编程` as tofu boxes, and two figure labels had minor overlaps.
   - *Fix:* Configured `Microsoft YaHei` first in `plt.rcParams["font.sans-serif"]`, replaced `∉` with `not in`, adjusted annotation positions, and visually re-verified every PNG with zero warnings.

## 3. Scientific Learnings from Empirical Observation
- **Do not cap constrained decoding studies at 256 tokens!** Letting `Qwen/Qwen3.5-2B` run open-ended into the thousands of tokens revealed phenomena invisible at 256 tokens: CamelCase compounding (~step 901), apostrophe hijacking (`don't` → `donut holes` @1,131), cross-prompt encyclopedic attractors, international surname avalanches (@2,350–3,225), pure syllabic gibberish (@3,226–3,263), and an astonishing 62-token spontaneous meta-English self-correction (@3,264–3,325).
- **Direct close reading catches what automated metrics miss:** Automated English perplexity or CoLA classifiers would have blindly lumped `Socket编程`, lowercase concept loops, associative encyclopedia walks, pure syllabic gibberish, and spontaneous meta-English self-correction into a single flat "bad" score—missing the richest mechanistic discoveries in the data.
