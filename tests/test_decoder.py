"""Unit tests for NeverRepeatGeneratedLogitsProcessor and StopFileStoppingCriteria.

Local explanation:
    Verifies uniqueness invariants over 2,000 synthetic steps, prompt-token
    exemption, EOS suppression, unused vocab-padding masking, exact hand-checked
    unconstrained probability/rank math, stop-file termination, and bit-exact
    resumption parity.

Global context:
    Test-driven verification layer ensuring the core decoding math cannot
    silently leak repeated tokens, ban prompt words, or diverge on `--resume`.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from never_repeating_llm.decoder import (
    NeverRepeatGeneratedLogitsProcessor,
    StopFileStoppingCriteria,
)


def _dummy_decoder(tid: int) -> str:
    """Deterministic synthetic token-to-string decoder for unit tests."""
    return f"<tok_{tid}>"


def test_uniqueness_invariant_2000_steps() -> None:
    """Verify 2,000 steps of greedy selection produce 2,000 strictly unique tokens."""
    vocab_size = 2050
    valid_vocab_size = 2010
    eos_ids = {2005, 2006}
    prompt_ids = [0, 1, 2, 3, 4]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    proc = NeverRepeatGeneratedLogitsProcessor(
        prompt_length=len(prompt_ids),
        vocab_size=vocab_size,
        valid_vocab_size=valid_vocab_size,
        suppressed_eos_ids=eos_ids,
        special_token_ids={2005, 2006, 2007},
        token_decoder=_dummy_decoder,
    )

    # Construct fixed scores heavily preferring token 0, then 1, then EOS, then lower IDs.
    base_scores = torch.linspace(10.0, -10.0, steps=vocab_size, dtype=torch.float32).unsqueeze(0)
    base_scores[0, 2005] = 50.0  # EOS has highest raw logit every single step
    base_scores[0, 2020] = 60.0  # Out-of-tokenizer padding slot has even higher logit

    generated: list[int] = []
    for step in range(2000):
        masked = proc(input_ids, base_scores)
        chosen = int(torch.argmax(masked, dim=-1).item())
        generated.append(chosen)
        input_ids = torch.cat([input_ids, torch.tensor([[chosen]], dtype=torch.long)], dim=1)
        assert proc.records[-1].step == step
        assert proc.records[-1].unique_tokens_so_far == step + 1

    # Strict uniqueness: every generated token ID occurs at most once.
    assert len(generated) == 2000
    assert len(set(generated)) == 2000
    # Prompt tokens 0..4 MUST NOT be banned and should be picked first.
    assert generated[:5] == [0, 1, 2, 3, 4]
    # Suppressed EOS and out-of-tokenizer padding slots MUST NEVER appear.
    assert eos_ids.isdisjoint(generated)
    assert all(tid < valid_vocab_size for tid in generated)


def test_exact_hand_computed_probabilities_and_ranks() -> None:
    """Check unconstrained rank, chosen prob, generated banned mass, and EOS prob analytically."""
    vocab_size = 6
    valid_vocab_size = 5  # Slot 5 is padded / invalid
    eos_ids = {4}
    prompt_ids = [0, 1]

    proc = NeverRepeatGeneratedLogitsProcessor(
        prompt_length=2,
        vocab_size=vocab_size,
        valid_vocab_size=valid_vocab_size,
        suppressed_eos_ids=eos_ids,
        special_token_ids={4, 3},
        token_decoder=_dummy_decoder,
    )

    # Step 0 logits: token 4 (EOS) = 3.0, token 2 = 2.0, token 0 = 1.0, token 3 = 1.0 (tie!), token 1 = 0.0, pad 5 = 4.0
    logits_0 = torch.tensor([[1.0, 0.0, 2.0, 1.0, 3.0, 4.0]], dtype=torch.float32)
    probs_0 = torch.softmax(logits_0[0], dim=-1)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    masked_0 = proc(input_ids, logits_0)
    chosen_0 = int(torch.argmax(masked_0[0]).item())
    # Pad (5) and EOS (4) are statically masked, so token 2 (logit 2.0) must win!
    assert chosen_0 == 2
    rec0 = proc.records[0]
    assert rec0.unconstrained_top1_id == 5
    assert rec0.was_top1_banned is True
    assert rec0.chosen_rank == 3  # Strictly below pad(5)=4.0 and EOS(4)=3.0
    assert math.isclose(rec0.chosen_prob, float(probs_0[2].item()), rel_tol=1e-6)
    assert math.isclose(rec0.generated_banned_prob_mass, 0.0, abs_tol=1e-7)
    assert math.isclose(rec0.eos_prob, float(probs_0[4].item()), rel_tol=1e-6)
    assert rec0.is_special_token is False

    # Step 1: append token 2; now token 2 is generated-banned, so tie between 0 and 3 (both 1.0) goes to 0!
    input_ids = torch.cat([input_ids, torch.tensor([[chosen_0]], dtype=torch.long)], dim=1)
    masked_1 = proc(input_ids, logits_0)
    chosen_1 = int(torch.argmax(masked_1[0]).item())
    assert chosen_1 == 0
    rec1 = proc.records[1]
    assert rec1.chosen_rank == 4  # Below 5, 4, 2; tied with 3 but 0 < 3 wins tie-break
    assert math.isclose(rec1.generated_banned_prob_mass, float(probs_0[2].item()), rel_tol=1e-6)

    # Step 2: append token 0; now token 3 wins and `is_special_token` must be True!
    input_ids = torch.cat([input_ids, torch.tensor([[chosen_1]], dtype=torch.long)], dim=1)
    masked_2 = proc(input_ids, logits_0)
    chosen_2 = int(torch.argmax(masked_2[0]).item())
    assert chosen_2 == 3
    rec2 = proc.records[2]
    assert rec2.chosen_rank == 5  # Below 5, 4, 2, and tied-earlier 0
    assert rec2.is_special_token is True


def test_stop_file_and_vocab_exhaustion_stopping_criteria(tmp_path: Path) -> None:
    """Verify StopFileStoppingCriteria halts on stop-file creation and vocab exhaustion."""
    stop_file = tmp_path / "demo.stop"
    proc = NeverRepeatGeneratedLogitsProcessor(
        prompt_length=1,
        vocab_size=4,
        valid_vocab_size=3,  # Valid IDs: 0, 1, 2
        suppressed_eos_ids={2},  # Only 0 and 1 can ever be emitted
        special_token_ids={2},
        token_decoder=_dummy_decoder,
    )
    criteria = StopFileStoppingCriteria(stop_file=stop_file, processor=proc)

    input_ids = torch.tensor([[0]], dtype=torch.long)
    scores = torch.tensor([[1.0, 0.5, 5.0, 6.0]], dtype=torch.float32)

    # Step 0 emits token 0; 1 valid token (id 1) remains -> should NOT stop yet.
    masked_0 = proc(input_ids, scores)
    chosen_0 = int(torch.argmax(masked_0[0]).item())
    assert chosen_0 == 0
    input_ids = torch.cat([input_ids, torch.tensor([[chosen_0]], dtype=torch.long)], dim=1)
    assert criteria(input_ids, masked_0) is False

    # Touch stop file -> MUST return True with stop_reason="stop_file".
    stop_file.write_text("stop\n", encoding="utf-8")
    assert criteria(input_ids, masked_0) is True
    assert criteria.stop_reason == "stop_file"

    # Remove stop file and take the final remaining valid token (id 1) -> vocab_exhausted!
    stop_file.unlink()
    criteria.stop_reason = None
    masked_1 = proc(input_ids, scores)
    chosen_1 = int(torch.argmax(masked_1[0]).item())
    assert chosen_1 == 1
    input_ids = torch.cat([input_ids, torch.tensor([[chosen_1]], dtype=torch.long)], dim=1)
    assert criteria(input_ids, masked_1) is True
    assert criteria.stop_reason == "vocab_exhausted"


def test_resume_matches_uninterrupted_trajectory() -> None:
    """Verify resuming mid-rollout produces identical token IDs and step indices."""
    torch.manual_seed(42)
    vocab_size = 50
    eos_ids = {49}
    prompt_ids = [5, 6, 7]
    step_logits = [torch.randn(1, vocab_size, dtype=torch.bfloat16) for _ in range(20)]

    # Uninterrupted 20-step run.
    full_proc = NeverRepeatGeneratedLogitsProcessor(
        prompt_length=3,
        vocab_size=vocab_size,
        valid_vocab_size=vocab_size,
        suppressed_eos_ids=eos_ids,
        special_token_ids=eos_ids,
        token_decoder=_dummy_decoder,
    )
    ids_full = torch.tensor([prompt_ids], dtype=torch.long)
    for logits in step_logits:
        masked = full_proc(ids_full, logits)
        nxt = int(torch.argmax(masked[0]).item())
        ids_full = torch.cat([ids_full, torch.tensor([[nxt]], dtype=torch.long)], dim=1)

    # Interrupted at step 8, then resumed with `initial_generated_ids`.
    first_8 = [rec.token_id for rec in full_proc.records[:8]]
    resumed_proc = NeverRepeatGeneratedLogitsProcessor(
        prompt_length=3,
        vocab_size=vocab_size,
        valid_vocab_size=vocab_size,
        suppressed_eos_ids=eos_ids,
        special_token_ids=eos_ids,
        token_decoder=_dummy_decoder,
        initial_generated_ids=first_8,
    )
    ids_resumed = torch.tensor([prompt_ids + first_8], dtype=torch.long)
    for logits in step_logits[8:]:
        masked = resumed_proc(ids_resumed, logits)
        nxt = int(torch.argmax(masked[0]).item())
        ids_resumed = torch.cat([ids_resumed, torch.tensor([[nxt]], dtype=torch.long)], dim=1)

    assert torch.equal(ids_full, ids_resumed)
    assert [r.step for r in resumed_proc.records] == list(range(8, 20))
    assert [r.token_id for r in resumed_proc.records] == [
        r.token_id for r in full_proc.records[8:]
    ]
    assert [r.chosen_rank for r in resumed_proc.records] == [
        r.chosen_rank for r in full_proc.records[8:]
    ]


def test_duplicate_initial_ids_raises() -> None:
    """Reject corrupt checkpoints containing duplicate generated token IDs."""
    with pytest.raises(ValueError, match="duplicate"):
        NeverRepeatGeneratedLogitsProcessor(
            prompt_length=2,
            vocab_size=10,
            valid_vocab_size=10,
            suppressed_eos_ids={9},
            special_token_ids={9},
            token_decoder=_dummy_decoder,
            initial_generated_ids=[1, 2, 1],
        )
