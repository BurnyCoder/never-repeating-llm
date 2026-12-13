# Literature Review: Token Repetition Constraints, Degeneration, and Unique-Token Decoding in LLMs

**Date:** 2026-12-13  
**Project:** `never-repeating-llm`

---

## 1. Research Question & Conceptual Framing

This project investigates the extreme boundary of anti-repetition decoding:

> Given an autoregressive language model (**`Qwen/Qwen3.5-2B`**), if at every generation step we strictly forbid all previously generated token IDs and select the single most probable remaining token (**greedy unigram-banned decoding**, equivalent to generated-only `no_repeat_ngram_size=1` with EOS suppressed), **how many tokens does it generate before it stops making sense, and what failure or evasion strategies appear along the way?**

To situate this question rigorously in prior NLP and ML research, we review five intersecting literatures: (1) neural text degeneration and the "repeat curse," (2) inference-time anti-repetition decoding constraints, (3) statistical laws of vocabulary growth (Zipf's and Heaps' laws) under Byte-Pair Encoding (BPE), (4) constrained generation and out-of-distribution logit masking, and (5) Qwen 3.5's hybrid linear/full attention architecture.

---

## 2. Glossary of Key Terms (Layman & Expert Explanations)

| Term | Layman Explanation | Expert / Technical Definition |
| :--- | :--- | :--- |
| **Autoregressive Language Model** | A text model that writes one piece ("token") at a time, using everything written so far to guess the next piece. | A sequence model factorizing joint probability as $P(y_{1:T}\mid x)=\prod_{t=1}^T P_\theta(y_t \mid x, y_{<t})$. |
| **Token & Byte-Pair Encoding (BPE)** | Rather than words or letters, modern models read and write subword chunks (like `" the"`, `"ing"`, or `"."`) from a fixed dictionary. | Subword vocabulary $V$ learned via iterative frequency-based byte-pair merges (Sennrich et al., 2016; Qwen 3.5 uses $|V| = 248{,}320$ tokens). Different whitespace/casing variants (`" the"`, `"The"`, `"the"`) map to distinct token IDs. |
| **Logits & Softmax Probability** | Raw scores the model assigns to every possible next piece, converted into percentages that sum to 100%. | Pre-normalization scores $z_t \in \mathbb{R}^{|V|}$ mapped to $P(v \mid x, y_{<t}) = \operatorname{softmax}(z_t)_v$. |
| **Greedy Decoding (`argmax`)** | Always picking the single highest-scoring next piece with zero randomness. | Deterministic decoding $y_t = \arg\max_{v \in V} z_t[v]$. |
| **Logits Processor (`no_repeat_ngram_size=n`)** | A filter applied right before picking the next piece that crosses out any choice which would repeat an earlier sequence of $n$ pieces. | Inference-time transformation $\tilde{z}_t = f(z_t, y_{<t})$ setting $\tilde{z}_t[v] = -\infty$ for any $v$ forming a previously seen $n$-gram (Hugging Face [`NoRepeatNGramLogitsProcessor`](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py)). At $n=1$, every previously seen token is permanently masked. |
| **Zipf's Law** | In any natural text, a handful of common words ("the", "of", "and") make up a huge share of all words, while most words appear rarely. | Empirical power-law rank-frequency distribution $f(r) \propto r^{-\alpha}$ ($\alpha \approx 1$). |
| **Heaps' Law** | As a text gets longer, the number of *new* distinct words grows slower and slower because common words keep getting reused. | Empirical sublinear vocabulary growth $V(N) = k N^\beta$ with $0.4 < \beta < 0.8$ for natural prose; strict unique-token decoding forces $\beta = 1, k = 1$ ($V(N) = N$), violating natural language statistics. |
| **Gated DeltaNet (Hybrid Linear Attention)** | A faster way of remembering earlier text using a compact fixed-size summary memory in most layers, paired with full look-back attention every fourth layer. | Linear-time recurrent attention using gated delta-rule state updates ([Yang et al., 2024](https://arxiv.org/abs/2412.06464)), interleaved 3:1 with Grouped-Query Full Attention (GQA) in `Qwen/Qwen3.5-2B`. |

---

## 3. Core Prior Literature

### 3.1 Neural Text Degeneration & The Repeat Curse
- **Holtzman et al. (2019/2020), *The Curious Case of Neural Text Degeneration*** ([arXiv:1904.09751](https://arxiv.org/abs/1904.09751)): Demonstrated that maximization-based decoding (greedy search and beam search) on open-ended text causes severe repetition loops, whereas human text follows a higher-variance, non-monotonic probability profile. Introduced Nucleus (Top-$p$) Sampling.
- **Welleck et al. (2019/2020), *Neural Text Generation with Unlikelihood Training*** ([arXiv:1908.04319](https://arxiv.org/abs/1908.04319)): Formalized how maximum-likelihood estimation (MLE) assigns excessive probability to repetitive tokens and prefixes, creating self-reinforcing positive feedback loops during autoregressive rollout.
- **Yao et al. (ACL 2025), *Understanding the Repeat Curse in Large Language Models from a Feature Perspective*** ([arXiv:2504.14218](https://arxiv.org/abs/2504.14218)): Used Sparse Autoencoders (SAEs) to identify internal monosemantic "repetition features" driving runaway loops in LLMs.
- **Wang et al. (2025), *Induction Head Toxicity Mechanistically Explains Repetition Curse in Large Language Models*** ([arXiv:2505.13514](https://arxiv.org/abs/2505.13514)): Linked verbatim repetition loops directly to induction-head circuits copying earlier context spans.

**Implication for our study:** While almost all prior work studies the **excess-repetition** failure mode of greedy decoding, our study probes the **exact dual extreme**: what happens when greedy decoding is given an *infinite* unigram repetition ban so repetition is mathematically impossible ($V(N) = N$).

### 3.2 Hard and Soft Anti-Repetition Decoding Controls
- **Paulus et al. (2017/2018), *A Deep Reinforced Model for Abstractive Summarization*** ([arXiv:1705.04304](https://arxiv.org/abs/1705.04304)): Introduced hard $n$-gram blocking (specifically trigram blocking, $n=3$) during beam search to prevent repeated phrases in summaries. This directly motivated Hugging Face `transformers`' [`NoRepeatNGramLogitsProcessor`](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py).
- **Keskar et al. (2019), *CTRL: A Conditional Transformer Language Model for Controllable Generation*** ([arXiv:1909.05858](https://arxiv.org/abs/1909.05858)): Introduced soft multiplicative `repetition_penalty` ($\theta > 1$), scaling down logits of previously appearing tokens rather than banning them completely—precisely because hard unigram bans destroy grammatical glue words.
- **Su et al. (2022), *A Contrastive Framework for Neural Text Generation*** ([arXiv:2202.06417](https://arxiv.org/abs/2202.06417)): Introduced Contrastive Search, balancing next-token likelihood against hidden-state cosine similarity to prior context tokens to suppress degeneration without breaking syntax.
- **Weidmann, Roush et al. (2026), *Don't Repeat Yourself: Stopping Verbatim Loops at Sampling Time*** ([arXiv:2608.22761](https://arxiv.org/abs/2608.22761)) and **Chen & Wang (2026), *When Do Repetition Loops Lock? Truncation Sampling, Bounded Penalties, and a Blind Spot in DRY*** ([arXiv:2610.24715](https://arxiv.org/abs/2610.24715)): Showed that modern loop suppression penalizes *suffix-continuations* (with sequence-breakers protecting punctuation/structure) rather than banning individual unigrams.

**Critical Implementation Detail from Upstream Hugging Face `transformers`:**  
In Hugging Face [`transformers/generation/logits_process.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py), `NoRepeatNGramLogitsProcessor(ngram_size=1)` inspects the entire `input_ids` tensor (prompt + generated tokens for decoder-only causal LMs). For our primary experiment, we explicitly isolate **generated-only** tokens (keeping prompt tokens usable) and suppress EOS tokens so the model cannot exit early—a cleaner probe of pure self-induced token exhaustion.

### 3.3 Zipf's Law, Heaps' Law, and BPE Tokenization Artifacts
- **Mikhaylovskiy (Findings of EMNLP 2025), *Zipf's and Heaps' Laws for Tokens and LLM-generated Texts*** ([ACL Anthology 2025.findings-emnlp.837](https://aclanthology.org/2025.findings-emnlp.837/)): Analyzed how modern BPE-tokenized LLMs follow Zipfian rank-frequency decay and sublinear Heaps' vocabulary growth ($V(N) = k N^\beta$, $\beta < 1$).
- **Random Text & Critical Length (2025), *Random Text, Zipf's Law, Critical Length, and Implications for Large Language Models*** ([arXiv:2511.08000](https://arxiv.org/abs/2511.08000)): Showed how Zipfian frequency concentration is structurally intertwined with segmentation/whitespace tokens.

**Theoretical Consequence for Never-Repeating BPE Decoding:**  
Under Zipf's law, the top ~20–50 English BPE tokens (`" the"`, `","`, `"."`, `" and"`, `" of"`, `" to"`, `" a"`, `" in"`, `" is"`, `"\n"`, etc.) carry a massive fraction of probability mass at almost every step. Forbidding any generated token ID from recurring forces $\beta = 1$ (linear type growth $V(t) = t$). However, unlike word-level constraints, **BPE vocabularies contain multiple distinct token IDs that spell or approximate the same surface word** (e.g., `" the"` vs. `"The"` vs. `"the"` vs. `"t" + "he"`, or `"."` vs. `".\n"` vs. `".\n\n"`, or multilingual equivalents across Qwen 3.5's 201 languages). Thus, an LLM under hard unigram token banning faces a fascinating sequence of forced adaptations:
1. Natural syntactic avoidance / synonym substitution,
2. BPE surface-form workarounds (case changes, whitespace/subword splits, alternate punctuation tokens),
3. Register / structural shifts (telegraphic prose, lists, headers, markup),
4. Multilingual code-switching or out-of-distribution tail-token drift,
5. Sustained complete gibberish once even viable subword bridges are exhausted or the context itself becomes fatally out-of-distribution (exposure bias).

### 3.4 Target Model Architecture: Qwen 3.5 2B
- **Model Repository:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, Apache 2.0 license).
- **Architecture:** `Qwen3_5ForConditionalGeneration` with 2,274,069,824 total parameters (2.27B; `bfloat16` weights + `float32` norms), 24 text decoder layers (`hidden_size=2048`, `intermediate_size=6144`, `vocab_size=248,320`, `tie_word_embeddings=True`, `max_position_embeddings=262,144`), interleaving 18 **Gated DeltaNet** linear attention layers ([Yang et al., 2024](https://arxiv.org/abs/2412.06464)) with 6 **Gated Full Attention** GQA layers (8 Q heads, 2 KV heads, `head_dim=256`, `partial_rotary_factor=0.25`) in a repeating 3:1 pattern.
- **Why this matters for long-horizon unique-token generation:** Because 18 of 24 layers use fixed-size recurrent Gated DeltaNet states and only 6 layers store compact 2-head GQA KV caches, memory grows very slowly with sequence length—enabling open-ended generation over thousands of tokens natively in unquantized `bfloat16` on an 8 GB RTX 5070 Laptop GPU.

---

## 4. Identified Gap & Novelty of This Study

While prior work notes qualitatively that `no_repeat_ngram_size=1` degrades fluency and instead develops softer penalties (`repetition_penalty`, Contrastive Search, DRY), **there is no systematic, token-trace-grounded close-reading study of open-ended never-repeating greedy decoding on a modern large-vocabulary (248k-token) hybrid linear-attention LLM (`Qwen/Qwen3.5-2B`)** documenting:
1. The exact token counts at which linguistic strain, syntactic failure, semantic loss, and sustained complete gibberish occur across diverse genres;
2. The exact BPE-level evasion strategies (subword splitting, whitespace/case variants, punctuation substitutes, code-switching) the model spontaneously invents when its preferred top-1 tokens are blocked;
3. The raw forward-pass logit dynamics (banned probability mass, unconstrained rank of the chosen token, EOS desire) paired directly with full, uncensored readable transcripts.
