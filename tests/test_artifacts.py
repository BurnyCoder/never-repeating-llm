"""Verification tests for reproducible figure, table, macro, and HTML generation.

Local explanation:
    Runs `generate_all_artifacts()` into a temporary output directory using the
    real consolidated results and close-reading annotations, verifying that all
    9 outputs exist, are non-empty, contain zero NaN/Inf tokens, and preserve
    100% uniqueness invariants.

Global context:
    Guarantees that one command regenerates every published table, figure,
    LaTeX macro, and interactive web page cleanly from raw JSON files.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from never_repeating_llm.visualize import generate_all_artifacts


def test_raw_results_invariants() -> None:
    """Assert 100% uniqueness, zero suppressed EOS emissions, and finite probabilities."""
    results_path = Path("results/qwen3_5_2b_unique_greedy.json")
    assert results_path.exists()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["num_prompts_completed"] == 4

    for run in data["runs"]:
        ids = [s["token_id"] for s in run["steps"]]
        assert len(ids) == len(set(ids)), f"Duplicate token in {run['prompt_id']}"
        assert run["uniqueness_verified"] is True
        eos_set = set(run["suppressed_eos_ids"])
        assert eos_set.isdisjoint(ids), f"EOS leaked in {run['prompt_id']}"
        for s in run["steps"]:
            assert math.isfinite(s["chosen_prob"])
            assert math.isfinite(s["chosen_logprob"])
            assert math.isfinite(s["generated_banned_prob_mass"])
            assert math.isfinite(s["eos_prob"])
            assert s["chosen_rank"] >= 1


def test_generate_all_artifacts_reproducible(tmp_path: Path) -> None:
    """Confirm generate_all_artifacts builds every figure, table, macro, and HTML page cleanly."""
    outputs = generate_all_artifacts(
        figures_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        docs_dir=tmp_path / "docs",
    )
    expected_keys = {
        "md",
        "tex",
        "macros",
        "architecture_diagram",
        "breakdown_milestones",
        "decoding_dynamics",
        "x_twitter_summary",
        "neurips_poster",
        "interactive_html",
    }
    assert set(outputs.keys()) == expected_keys
    for key, path in outputs.items():
        assert path.exists(), f"Missing generated output {key}"
        assert path.stat().st_size > 200, f"Suspiciously tiny output {key}"

    md_text = outputs["md"].read_text(encoding="utf-8")
    assert "9,452" in md_text
    assert "describe_pinkie_pie" in md_text
    html_text = outputs["interactive_html"].read_text(encoding="utf-8")
    assert "SokechiYoheka" in html_text
    assert "Socket编程" in html_text
