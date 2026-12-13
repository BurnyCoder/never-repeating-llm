"""CLI launcher script for running open-ended never-repeating decoding on Qwen 3.5 2B.

Local explanation:
    Thin executable wrapper delegating directly to `never_repeating_llm.pipeline.main`.

Global context:
    Provides the documented command `uv run python scripts/run_experiment.py`.
"""

from never_repeating_llm.pipeline import main

if __name__ == "__main__":
    main()
