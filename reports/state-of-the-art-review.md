# State-of-the-Art Review: Decoding Controls, Token-Uniqueness Mechanics, and Coherence Evaluation

**Date:** 2026-12-13  
**Project:** `never-repeating-llm`

---

## 1. Current State of Anti-Repetition Decoding Algorithms

Modern LLM inference stacks (Hugging Face `transformers`, `vLLM`, `SGLang`, `llama.cpp`) deploy a spectrum of decoding interventions to prevent greedy repetition loops while preserving fluency:

| Method | Mechanism | Hard Ban or Soft Penalty? | Preserves Function Words? | Primary Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Greedy Decoding** | $y_t = \arg\max_v z_t[v]$ | None | Yes (often loops) | [Holtzman et al. (2019)](https://arxiv.org/abs/1904.09751) |
| **Nucleus (Top-$p$) Sampling** | Sample from smallest set with cumulative prob $\ge p$ | Stochastic sampling | Yes | [Holtzman et al. (2019)](https://arxiv.org/abs/1904.09751) |
| **CTRL `repetition_penalty`** | Divide positive logits (multiply negative logits) of seen tokens by $\theta > 1$ | Soft multiplicative | Mostly (unless $\theta \gg 1$) | [Keskar et al. (2019)](https://arxiv.org/abs/1909.05858) |
| **Trigram / $n$-gram Blocking** | Mask any token completing an existing $n$-gram ($n \ge 3$) to $-\infty$ | Hard ($n$-gram) | Yes | [Paulus et al. (2017)](https://arxiv.org/abs/1705.04304) |
| **Contrastive Search** | $\arg\max_{v \in V^{(k)}} (1-\alpha)P(v) - \alpha \max_j s(h_v, h_{y_j})$ | Soft hidden-state penalty | Yes | [Su et al. (2022)](https://arxiv.org/abs/2202.06417) |
| **DRY / DRY-C Sampling** | Penalize tokens extending an exact suffix match; ignore sequence breakers | Soft suffix-specific | Yes | [Weidmann et al. (2026)](https://arxiv.org/abs/2608.22761); [Chen & Wang (2026)](https://arxiv.org/abs/2610.24715) |
| **Strict Unigram Ban (`n=1`, Ours)** | Mask every previously generated token ID (and EOS) to $-\infty$, then greedy `argmax` | **Hard absolute unigram ban** | **No** — deliberately exhausts them | Extreme boundary of HF [`NoRepeatNGramLogitsProcessor`](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py) |

---

## 2. State-of-the-Art Engineering Practice for Long-Horizon Logits Processing

When running open-ended unique-token decoding over thousands of steps in PyTorch / Hugging Face `transformers`:
1. **Use official `LogitsProcessor` + `StoppingCriteria` hooks inside `model.generate()`** rather than hand-rolling autoregressive KV-cache loops. This is especially critical for **Qwen 3.5's hybrid architecture** (`Qwen3_5ForConditionalGeneration`), whose cache tracks both standard GQA key-value tensors (6 layers) and Gated DeltaNet recurrent + 1D convolution states (18 layers).
2. **$O(1)$ GPU Boolean Masking:** Standard `NoRepeatNGramLogitsProcessor` rebuilds Python dictionaries/sets over sequence history at each step ($O(t)$ per step, $O(T^2)$ total). Maintaining a persistent GPU boolean tensor `banned_mask` of shape `(1, vocab_size)` and flipping a single bit `banned_mask[0, new_id] = True` per step reduces masking to $O(1)$ per step and $O(T)$ total.
3. **Constant-Memory Diagnostic Logging (`output_scores=False`):** Retaining full `(vocab_size=248,320)` logit vectors across $T$ steps consumes $\sim 1\text{ MB/step}$ ($10\text{ GB}$ at 10,000 steps). Computing scalar diagnostics in `float32` inside the processor and flushing one compact JSONL line per step keeps memory constant regardless of horizon length.
4. **Exact Unquantized Precision (`bfloat16`):** Greedy `argmax` decoding is chaotic—a single top-1/top-2 tie flip caused by 4-bit or 8-bit quantization diverges the entire downstream trajectory. Running `Qwen/Qwen3.5-2B` natively in its trained `bfloat16` dtype on GPU eliminates quantization drift completely.

---

## 3. Evaluation Practice: Why Direct Close Reading Is Scientifically Primary Here

In standard LLM evaluation benchmarks, automated coherence proxies (reference-LM perplexity, CoLA grammaticality classifiers, embedding drift, or LLM-as-a-judge) are commonly used to scale across thousands of generations. However, under strict unique-token BPE constraints, automated proxies face severe failure modes:
- **BPE tokenization exploits** (e.g., splitting `"the"` into `"t"+"he"` or emitting `"The"` mid-sentence) can confuse sentence splitters and CoLA classifiers while remaining intelligible to a human reader—or conversely, rare poetic synonyms can spike reference perplexity while still making perfect sense.
- **Multilingual code-switching** breaks English-only grammaticality classifiers even when the non-English continuation is locally meaningful.
- **LLM-as-a-judge** introduces model-family bias, prompt-rubric sensitivity, and position bias.

For a focused, open-ended single-model study (**6 prompts on `Qwen/Qwen3.5-2B`**), **direct close reading of every complete rollout** (anchored by pre-specified milestone definitions and verbatim token-indexed quotes, with zero automated judges or proxy metrics) provides direct ground-truth qualitative observation of *exactly* when and how text stops making sense—complemented strictly by exact mathematical observables from the model's own forward pass (blocked top-1 token, chosen rank, unconstrained probability, and banned probability mass).
