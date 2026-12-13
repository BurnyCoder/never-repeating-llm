# Never-Repeating LLM: Open-Ended Unique-Token Greedy Decoding on Qwen 3.5 2B

[![GitHub Pages Interactive Explorer](https://img.shields.io/badge/Interactive_Token_Explorer-GitHub_Pages-0284c7?style=for-the-badge)](https://burnycoder.github.io/never-repeating-llm/)
[![Paper PDF](https://img.shields.io/badge/Paper-reports%2Fpaper.pdf-dc2626?style=for-the-badge)](reports/paper.pdf)
[![Model](https://img.shields.io/badge/Model-Qwen%2FQwen3.5--2B-7c3aed?style=for-the-badge)](https://huggingface.co/Qwen/Qwen3.5-2B)
[![Results Dataset](https://img.shields.io/badge/Dataset-Hugging_Face-f59e0b?style=for-the-badge)](https://huggingface.co/datasets/BurnyCoder/never-repeating-llm-results)

What happens if an autoregressive language model is **never allowed to emit the same token twice**?

In this study, we take **[`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B)** (2.27B parameters, 24-layer 3:1 hybrid Gated DeltaNet + GQA architecture, 248,320-token multilingual BPE vocabulary) in exact unquantized `bfloat16`, mask all previously **generated** token IDs (plus EOS stop tokens) to $-\infty$ at every step, pick the single most probable (`argmax`) remaining token, and let it generate **open-ended** while reading the stream live — with **zero automated judges or proxy coherence metrics**.

Across **4 open-ended rollouts totaling 9,452 strictly unique tokens** (zero repeats, zero special tokens emitted), we find that:
- **Coherent prose lasts 71–336 unique tokens (median 311.0):** Formatting-heavy Markdown (`book_python`) breaks at token **71**, while continuous prose survives **290–336 tokens** by dropping punctuation and function words.
- **Hypothesis H3 (complete gibberish before 1,000 tokens without recovery) was decisively falsified:** None of the four runs collapsed into sustained random gibberish before 1,000 tokens. Instead, `Qwen/Qwen3.5-2B` spontaneously escaped into **multi-thousand-token associative encyclopedic attractors** (human virtues, SI prefixes, electromagnetism, quantum gravity, materials fracture, international surnames) where blocked probability mass plunges from ~65% back to ~20–35%.
- **Six emergent BPE evasion tricks appeared verbatim:** single-word Chinese translation (`Socket编程`), lowercase verbatim concept-repetition loops, CamelCase & spaceless word gluing, Cyrillic/Romance periodic-table suffixes (`argон`, `ferrua ferri ferro`), apostrophe hijacking (`don't` → `donut holes`), and — in our 3,640-token Pinkie Pie probe — **pure syllabic gibberish at tokens 3,226–3,263 (`SokechiYoheka...PuuhuQuhuVuChuDuuu`) immediately followed by a 62-token spontaneous meta-English self-correction referencing `"pink pie description"` over 3,260 unique tokens after the prompt!**

---

## Visual Summary (X / Twitter Graphic)

![X/Twitter Visual Summary](figures/x_twitter_summary.png)

## Conference Poster Overview (NeurIPS-Style)

![NeurIPS Poster Summary](figures/neurips_poster.png)

## Architecture Diagram

![Architecture Diagram](figures/architecture_diagram.png)

## Breakdown Milestones & Raw Forward-Pass Mechanics

![Breakdown Milestones Timeline](figures/breakdown_milestones.png)

![Raw Forward-Pass Decoding Dynamics](figures/decoding_dynamics.png)

> **Interactive Explorer:** Open **[`docs/index.html`](https://burnycoder.github.io/never-repeating-llm/)** to click any of the **9,452 unique tokens** across all 4 rollouts and inspect its exact token ID, `repr()`, blocked top-1 choice, unconstrained rank, probability, banned probability mass, and close-reading regime band.

---

## Quantitative & Direct Close-Reading Summary Table

*Auto-generated strictly from [`results/qwen3_5_2b_unique_greedy.json`](results/qwen3_5_2b_unique_greedy.json) and [`results/close_reading_annotations.json`](results/close_reading_annotations.json) via [`scripts/generate_artifacts.py`](scripts/generate_artifacts.py) (see [`results/tables/summary_table.md`](results/tables/summary_table.md)).*

| Prompt (`id`) | Origin | Unique Tokens | 1st Blocked | `t_strain` | `t_syntax` | `t_nonsense` | `t_gibberish` | Top-1 Blocked | Max Rank | Mean Ban Mass | Peak EOS Prob | Special Toks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `story_lighthouse` | preregistered | 2,299 | 24 | 58 | 204 | **336** | Not reached | 941 (40.9%) | 30 | 36.3% | 0.78% (@1126) | 0 |
| `book_python` | user_exploratory | 2,057 | 21 | 21 | 35 | **71** | Not reached | 971 (47.2%) | 17 | 41.4% | 11.40% (@410) | 0 |
| `lore_mlp` | user_exploratory | 1,456 | 8 | 8 | 146 | **332** | Not reached | 460 (31.6%) | 12 | 28.6% | 11.61% (@98) | 0 |
| `describe_pinkie_pie` | user_exploratory | 3,640 | 4 | 4 | 112 | **290** | 3226 | 1,694 (46.5%) | 107 | 40.4% | 10.92% (@3284) | 0 |
| **Aggregate (4 runs)** | 1 prereg. + 3 explor. | **9,452** | med 14.5 | med 14.5 | med 129.0 | **med 311.0** | 1/4 (@3226) | 4,066 (43.0%) | max 107 | avg 36.7% | max 11.61% | 0 |

### Plain-Language Takeaways (What Worked Better vs. Worse)
- **Continuous prose survives ~4.5× longer than Markdown outlines:** Free-flowing prose (`story_lighthouse`: 336, `lore_mlp`: 332, `describe_pinkie_pie`: 290) adapts gracefully by dropping commas, periods, and small glue words, whereas Markdown formatting (`book_python`: 71) crashes immediately once `.`, `**`, and `\n` are spent (`2Chapter One** Foundations & Syntax:**`).
- **Why it didn't collapse into gibberish quickly:** Once it stops trying to write grammatical sentences, listing loosely associated words without punctuation (virtues → physics → biology → foods → surnames) barely triggers the ban — banned probability mass actually *drops* after `t_nonsense`!
- **Note on scope:** Phase 1 ran strictly one model (`Qwen/Qwen3.5-2B`) and one setup per project scope. Deferred baselines, random-ban controls, and ablations (R2–R10) are documented in [`reports/planned-runs.md`](reports/planned-runs.md).

---

## Concrete Verbatim Model Outputs & Smoking-Gun Case Studies

Full verbatim transcripts for every rollout live in [`results/transcripts/`](results/transcripts/):
- [`story_lighthouse.md`](results/transcripts/story_lighthouse.md) · [`book_python.md`](results/transcripts/book_python.md) · [`lore_mlp.md`](results/transcripts/lore_mlp.md) · [`describe_pinkie_pie.md`](results/transcripts/describe_pinkie_pie.md)

| Phenomenon | Prompt & Exact Step | Verbatim Output Excerpt | Mechanistic Cause in Raw Logits |
| :--- | :--- | :--- | :--- |
| **1-Word Chinese Swap** | `book_python` @281 | `...DNS Resolvers Socket编程 Multithreading...` | Wanted `' Programming'` (banned @2, ban mass 82.4%); emitted Chinese `'编程'` at rank 2 ($p=0.054$). |
| **Case-Flipping Concept Loop** | `book_python` @383–411 | `Canary Releases Blue-Green Deployments ... Load Balancing` → `strategies canary deployments blue-green releases ... load balancing` | Lowercase BPE tokens have distinct IDs from Title-Case tokens, letting the model repeat the exact same DevOps topics. |
| **CamelCase Compounding** | `book_python` @901+ | `SpatialAudio`, `PhysicallyBasedRendering`, `SupportVectorMachine`, `FloydWarshallBellFordEdmondsMinCostMaximumMatching` | Unlocks a disjoint pool of spaceless BPE tokens once space-prefixed words grow congested. |
| **Apostrophe Hijack** | `story_lighthouse` @1,125–1,132 | `G W T P ... L S D... wait stop counting numbers donut holes stars galaxies...` | Peak rank 30 (`'...'`) triggered `'wait stop counting numbers don'`; banning `"'t"` (spent @4 in `"didn't"`, ban 99.9%) forced `'ut'` → `donut holes` → astrophysics! |
| **Cyrillic + Latin Suffix Hack** | `story_lighthouse` @1,340–1,445 | `oxygen nitrogen argон helium ... gallum indiam cadmia germani ... ferrua ferri ferro` | After English `'-ium'` and `'on'` were exhausted, substituted Cyrillic `'он'` and Romance suffixes. |
| **Name Mutation Across 3,278 Tokens** | `describe_pinkie_pie` @2, @55, @3280 | `Pinkie Pie` → `Pinky` → `pink pie description` | Banning `'ie'` at step 2 forced `'y'` at step 55 (ban 100%) and still blocked `'ie'` 3,278 tokens later! |
| **Pure Syllabic Gibberish → Meta-Recovery** | `describe_pinkie_pie` @3,226–3,325 | `SokechiYoheka...PuuhuQuhuVuChuDuuu... etc.) — wait no I need stop here - let us focus only pink pie description now please remove all these irrelevant details about math formulas phonetic spellouts nonsense sequences...` | After Japanese surnames collapsed into CV/VCV gibberish (ranks 22–90), `'...'` triggered a 62-token coherent self-correction (peak EOS 10.92% @3284) before banning `' from'` (@3323, ban 99.3%) tripped spaceless gluing (`booksdocumentaryfilmsseries...`). |

---

## Explaining the Method (Layman & Expert Terms)

- **Layman explanation:** Every AI writes text by choosing small pieces called *tokens* (usually whole words, parts of words, or punctuation). Normally it repeats common glue words like `" the"`, `","`, and `"."` constantly. Here we attach a permanent checklist to `Qwen/Qwen3.5-2B`: whenever it writes a token, we cross that token off forever, disable its "finish answer" button, and always pick its #1 remaining choice. Then we watch the live text stream ourselves to see exactly when and how language breaks down.
- **Expert explanation:** Natural prose obeys Zipf's rank-frequency law and sublinear Heaps' vocabulary growth ($V(N) = k N^\beta$, $0.4 < \beta < 0.8$; [Mikhaylovskiy, EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.837/)). Generated-only unigram blocking sets $\tilde{z}_t[v] = -\infty$ for all $v \in B_t = \{y_0,\dots,y_{t-1}\} \cup \mathcal{E} \cup \mathcal{P}$ and selects $y_t = \arg\max_v \tilde{z}_t[v]$ (`do_sample=False`, `repetition_penalty=1.0`, `eos_token_id=None`), forcing linear type growth ($\beta=1, V(t)=t$) on a 24-layer 3:1 hybrid Gated DeltaNet ([Yang et al., 2024](https://arxiv.org/abs/2412.06464)) + GQA model (`vocab_size=248,320`, `valid_vocab_size=248,077`). Unlike Hugging Face's built-in [`NoRepeatNGramLogitsProcessor`](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py), our processor exempts prompt tokens, pre-masks unused vocab padding slots `[248077, 248320)`, maintains an $O(1)$-per-step persistent GPU boolean mask, and keeps RAM constant (`output_scores=False`) while streaming exact `float32` forward-pass diagnostics.

### Literature Built Upon
- **Degeneration & Repeat Curse:** [Holtzman et al. (2019)](https://arxiv.org/abs/1904.09751), [Welleck et al. (2019)](https://arxiv.org/abs/1908.04319), [Yao et al. (ACL 2025)](https://arxiv.org/abs/2504.14218), [Induction Head Toxicity (2025)](https://arxiv.org/abs/2505.13514).
- **Anti-Repetition Decoding:** [Paulus et al. (2017)](https://arxiv.org/abs/1705.04304), [Keskar et al. (2019)](https://arxiv.org/abs/1909.05858), [Su et al. (2022)](https://arxiv.org/abs/2202.06417), [Weidmann et al. (2026, DRY)](https://arxiv.org/abs/2608.22761), [Chen & Wang (2026, DRY-C)](https://arxiv.org/abs/2610.24715).
- **Token Statistics & Architecture:** [Mikhaylovskiy (EMNLP 2025)](https://aclanthology.org/2025.findings-emnlp.837/), [Random Text & Zipf's Law (2025)](https://arxiv.org/abs/2511.08000), [Gated Delta Networks (Yang et al., 2024)](https://arxiv.org/abs/2412.06464).

---

## Data Flow & Features

```mermaid
flowchart LR
    P["configs/prompts.json"] --> L["model_loader.py<br/>Qwen/Qwen3.5-2B (BF16, GPU)"]
    L --> D["decoder.py<br/>O(1) GPU Unigram-Ban + StopFileCriteria"]
    D --> S["Live Streams & Checkpoints<br/>logs/*.log · results/live/*.txt<br/>results/checkpoints/*.jsonl · web/live.html"]
    S --> C["consolidate_results.py<br/>results/qwen3_5_2b_unique_greedy.json<br/>results/transcripts/*.md"]
    C --> R["Direct Close Reading<br/>results/close_reading_annotations.json"]
    C --> V["scripts/generate_artifacts.py"]
    R --> V
    V --> O["figures/*.png · results/tables/*<br/>docs/index.html · reports/paper.pdf"]
```

- **Key Features:** $O(1)$ GPU boolean masking, exact unquantized `bfloat16` trajectories, constant-memory open-ended generation, per-token flushed resumable JSONL checkpoints (`--resume`), lossless stop-file halting (`StopFileStoppingCriteria`), live browser monitor (`web/live.html`), interactive 9,452-token GitHub Pages explorer (`docs/index.html`), single-command figure/table/macro regeneration, full `pytest` TDD verification.
- **Technologies Used:** Python 3.12 (`uv`), PyTorch `2.11.0+cu128` (NVIDIA RTX 5070 Laptop GPU), Hugging Face `transformers==5.27.1`, `accelerate`, `safetensors`, `matplotlib`, `numpy`, `pytest`, `XeLaTeX` (MiKTeX), vanilla HTML5/Canvas/JS.

---

## Installation, Setup & Reproducibility

```powershell
# 1. Clone and configure local cache path (avoids filling C: drive)
git clone https://github.com/BurnyCoder/never-repeating-llm.git
cd never-repeating-llm
Copy-Item .env.example .env

# 2. Sync Python 3.12 + CUDA PyTorch + Transformers via uv
$env:UV_CACHE_DIR = "D:\AI\uv_cache"
uv sync --python 3.12

# 3. Verify all unit and artifact invariant tests (9/9 passing)
uv run pytest -v

# 4. Run open-ended live generation (single prompt or --skip-completed; --resume supported)
uv run python scripts/run_experiment.py --prompt-id story_lighthouse
# Optional live monitor in a second terminal:
# python -m http.server 8765  -> open http://localhost:8765/web/live.html
# Stop gracefully at any time by creating results/live/<prompt_id>.stop

# 5. Consolidate checkpoints & regenerate EVERY figure, table, macro, and docs/index.html
uv run python scripts/consolidate_results.py
uv run python scripts/generate_artifacts.py

# 6. Recompile the LaTeX paper (pulls all numbers from results/tables/)
Push-Location reports; xelatex -interaction=nonstopmode paper.tex; xelatex -interaction=nonstopmode paper.tex; Pop-Location
```

---

## Documentation & Reports Index
- [`reports/paper.pdf`](reports/paper.pdf) & [`reports/paper.tex`](reports/paper.tex) — Complete 9-page arXiv/NeurIPS-formatted manuscript.
- [`reports/summary.md`](reports/summary.md) — Executive summary.
- [`reports/preregistration.md`](reports/preregistration.md) — Pre-inference hypotheses (H1–H4), falsification criteria, and close-reading protocol.
- [`reports/literature-review.md`](reports/literature-review.md) & [`reports/state-of-the-art-review.md`](reports/state-of-the-art-review.md) — Grounded literature & SoTA reviews.
- [`reports/planned-runs.md`](reports/planned-runs.md) — Active Phase 1 run & deferred Phase 2+ baselines/controls/ablations (`R2`–`R10`).
- [`reports/experiments/experiments.md`](reports/experiments/experiments.md) & [`learnings.md`](reports/experiments/learnings.md) — Experiment log and engineering/scientific learnings.
- [`reports/reviews/`](reports/reviews/) — Independent adversarial reviews (preregistration, code, final audit).
- [`docs/methodology.md`](docs/methodology.md) — Technical documentation.

## Next Steps / To-Do List (Deferred Phase 2+)
- [x] Phase 1: Single-model, single-setup open-ended study on `Qwen/Qwen3.5-2B` (4 rollouts, 9,452 unique tokens)
- [x] Direct close reading, reproducible figures/tables, interactive GitHub Pages explorer, compiled `paper.pdf`, final audit, and Hugging Face dataset release
- [ ] Run remaining 5 preregistered prompts (`explain_gravity`, `essay_cities`, `howto_sourdough`, `history_printing`, `dialogue_cafe`)
- [ ] Run Phase 2 baselines & causal controls (`R2` unconstrained greedy, `R3` size-matched random-ban control, `R6` case/word-normalized BPE ban)
- [ ] Run Phase 3 scaling & mode ablations (`R5` natural EOS, `R8` `enable_thinking=True`, `R9` `Qwen3.5-2B-Base`, `R10` `Qwen3.5-0.8B` & `Qwen3.5-4B`)
