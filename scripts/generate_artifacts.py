"""Single-command reproducible generator for all figures, tables, macros, and web UI.

Local explanation:
    Reads `results/qwen3_5_2b_unique_greedy.json` and
    `results/close_reading_annotations.json` and regenerates every chart,
    Markdown/LaTeX table, LaTeX macro file, and the interactive GitHub Pages
    explorer (`docs/index.html`) with zero hand-typed numbers.

Global context:
    Implements the reproducibility guarantee: one command regenerates all
    downstream presentation artifacts directly from raw empirical JSON outputs.
"""

from __future__ import annotations

from never_repeating_llm.visualize import generate_all_artifacts


def main() -> None:
    """Regenerate all tables, figures, LaTeX macros, and interactive HTML."""
    outputs = generate_all_artifacts()
    print("Generated artifacts:")
    for name, path in outputs.items():
        print(f"  - {name:24s}: {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
