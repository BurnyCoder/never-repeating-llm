"""O(1)-masked never-repeating logits processor and graceful stop criteria.

Local explanation:
    Implements `NeverRepeatGeneratedLogitsProcessor` (a Hugging Face
    `LogitsProcessor` subclass) to ban every previously generated token ID plus
    configured EOS/stop token IDs and out-of-tokenizer padding slots, while
    computing exact unconstrained forward-pass diagnostics in constant RAM.
    Also implements `StopFileStoppingCriteria` (a `StoppingCriteria` subclass)
    for lossless human/agent-triggered stopping during live open-ended runs.

Global context:
    Core algorithmic module of `never_repeating_llm`. Grounded in Hugging Face's
    `NoRepeatNGramLogitsProcessor` design, specialized to generated-only n=1
    with O(1) GPU boolean masking so runs scale cleanly to thousands of tokens.

References:
    - HF `LogitsProcessor` & `NoRepeatNGramLogitsProcessor`:
      https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py
    - HF `StoppingCriteria`:
      https://github.com/huggingface/transformers/blob/main/src/transformers/generation/stopping_criteria.py
    - PyTorch `softmax` / `log_softmax` / `argmax`:
      https://pytorch.org/docs/stable/generated/torch.softmax.html
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from transformers import LogitsProcessor, StoppingCriteria


@dataclass(frozen=True)
class StepRecord:
    """Exact observational record captured from the model's raw logits at one step.

    Local explanation:
        Stores the chosen token identity, decoded text/repr, whether the model's
        unconstrained top-1 choice was blocked, exact unconstrained probability
        and 1-based rank of the chosen token, probability mass blocked on prior
        generated tokens vs. EOS tokens, and special-token flag.

    Global context:
        Serialized directly to per-step JSONL checkpoints and consolidated JSON
        traces; contains strictly raw model forward-pass observables and zero
        external judge or coherence proxy metrics.
    """

    step: int
    token_id: int
    token_text: str
    token_repr: str
    is_special_token: bool
    unconstrained_top1_id: int
    unconstrained_top1_text: str
    unconstrained_top1_prob: float
    was_top1_banned: bool
    chosen_prob: float
    chosen_logprob: float
    chosen_rank: int
    generated_banned_prob_mass: float
    eos_prob: float
    total_banned_prob_mass: float
    unique_tokens_so_far: int

    def to_dict(self) -> dict[str, object]:
        """Convert this step record to a JSON-serializable plain dictionary."""
        return asdict(self)


class NeverRepeatGeneratedLogitsProcessor(LogitsProcessor):
    """Ban every previously generated token ID (and EOS tokens) in O(1) per step.

    Local explanation:
        Maintains persistent device-resident boolean masks so each generation
        step flips only the single newly emitted token bit rather than scanning
        the entire sequence history. Prompt tokens before `prompt_length` are
        never added to the generated ban mask.

    Global context:
        Enforces the locked Phase 1 decoding rule from `reports/preregistration.md`:
        `B_t = {y_0, ..., y_{t-1}} U E`, `y_t = argmax_{v not in B_t} z_t[v]`,
        with zero RAM accumulation from stored logit matrices.
    """

    def __init__(
        self,
        *,
        prompt_length: int,
        vocab_size: int,
        valid_vocab_size: int,
        suppressed_eos_ids: set[int],
        special_token_ids: set[int],
        token_decoder: Callable[[int], str],
        initial_generated_ids: Sequence[int] | None = None,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> None:
        """Initialize ban sets, resume offset, and streaming callback."""
        if prompt_length < 0:
            raise ValueError(f"prompt_length must be >= 0, got {prompt_length}")
        if valid_vocab_size <= 0 or valid_vocab_size > vocab_size:
            raise ValueError(
                f"valid_vocab_size ({valid_vocab_size}) must lie in (0, {vocab_size}]"
            )

        # Store static configuration and lookup sets.
        self.prompt_length = prompt_length
        self.vocab_size = vocab_size
        self.valid_vocab_size = valid_vocab_size
        self.suppressed_eos_ids = {
            tid for tid in suppressed_eos_ids if 0 <= tid < vocab_size
        }
        self.special_token_ids = set(special_token_ids)
        self._token_decoder = token_decoder
        self._on_step = on_step

        # Validate any prior generated IDs supplied during `--resume`.
        prior_ids = list(initial_generated_ids or [])
        if len(set(prior_ids)) != len(prior_ids):
            raise ValueError("initial_generated_ids contains duplicate token IDs.")
        self._initial_generated_ids = prior_ids

        # Track synchronization watermark into `input_ids` and monotonically increasing step counter.
        self._synced_len = prompt_length + len(prior_ids)
        self._num_generated = len(prior_ids)
        self._step_index = len(prior_ids)
        self.records: list[StepRecord] = []

        # Device-resident tensors initialized lazily on the first `__call__`.
        self._device: torch.device | None = None
        self._generated_mask: torch.Tensor | None = None
        self._eos_mask: torch.Tensor | None = None
        self._static_ban_mask: torch.Tensor | None = None
        self._vocab_arange: torch.Tensor | None = None

    def _ensure_device_state(self, device: torch.device, score_vocab: int) -> None:
        """Allocate persistent boolean masks on the active compute device once."""
        if score_vocab != self.vocab_size:
            raise ValueError(
                f"Logits vocab dimension ({score_vocab}) != configured vocab_size ({self.vocab_size})."
            )
        if self._device == device and self._generated_mask is not None:
            return

        # Allocate boolean masks strictly on the model's logit device (CUDA or CPU).
        generated_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        if self._initial_generated_ids:
            idx = torch.tensor(self._initial_generated_ids, dtype=torch.long, device=device)
            generated_mask[idx] = True

        # Separate EOS mask for exact per-step `eos_prob` reporting.
        eos_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        if self.suppressed_eos_ids:
            eos_idx = torch.tensor(sorted(self.suppressed_eos_ids), dtype=torch.long, device=device)
            eos_mask[eos_idx] = True

        # Static ban mask combines suppressed EOS IDs and unused weight-matrix padding slots.
        static_ban_mask = eos_mask.clone()
        if self.valid_vocab_size < self.vocab_size:
            static_ban_mask[self.valid_vocab_size :] = True

        self._device = device
        self._generated_mask = generated_mask
        self._eos_mask = eos_mask
        self._static_ban_mask = static_ban_mask
        self._vocab_arange = torch.arange(self.vocab_size, dtype=torch.long, device=device)

    def remaining_valid_tokens(self) -> int:
        """Return how many unbanned valid vocabulary tokens remain available."""
        if self._generated_mask is None or self._static_ban_mask is None:
            # Before first forward pass, compute count analytically from Python sets.
            banned_valid = set(self._initial_generated_ids) | {
                tid for tid in self.suppressed_eos_ids if tid < self.valid_vocab_size
            }
            return self.valid_vocab_size - len(banned_valid)

        # Count unbanned entries directly on the persistent GPU/CPU boolean masks.
        combined_ban = self._generated_mask | self._static_ban_mask
        return int((~combined_ban).sum().item())

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Mask previously generated tokens and EOS to `-inf` and log raw step observables."""
        if input_ids.shape[0] != 1 or scores.shape[0] != 1:
            raise ValueError(
                f"NeverRepeatGeneratedLogitsProcessor expects batch size 1, got {input_ids.shape[0]}."
            )

        # Lazily materialize masks on the same device as `scores`.
        self._ensure_device_state(scores.device, int(scores.shape[-1]))
        assert self._generated_mask is not None
        assert self._eos_mask is not None
        assert self._static_ban_mask is not None
        assert self._vocab_arange is not None

        # Sync any newly appended generated tokens into `_generated_mask` in O(1).
        seq_len = int(input_ids.shape[1])
        if seq_len < self.prompt_length:
            raise ValueError(
                f"input_ids length ({seq_len}) is shorter than prompt_length ({self.prompt_length})."
            )
        if seq_len > self._synced_len:
            new_tokens = input_ids[0, self._synced_len : seq_len]
            self._generated_mask[new_tokens] = True
            self._synced_len = seq_len
            self._num_generated = int(self._generated_mask.sum().item())

        # Combine dynamic generated bans with static EOS + padding bans.
        combined_ban = self._generated_mask | self._static_ban_mask
        if bool(combined_ban.all().item()):
            raise RuntimeError("All valid vocabulary tokens have been exhausted.")

        # Cast raw logits to float32 for numerically exact softmax and log_softmax.
        # Note: bfloat16 -> float32 is exact and strictly order-preserving.
        raw_logits_f32 = scores[0].to(torch.float32)
        if not bool(torch.isfinite(raw_logits_f32).all().item()):
            raise RuntimeError(
                f"Non-finite logits detected at step {self._step_index} before masking."
            )
        probs = torch.softmax(raw_logits_f32, dim=-1)
        log_probs = torch.log_softmax(raw_logits_f32, dim=-1)

        # Measure raw unconstrained model preference prior to masking.
        top1_id = int(torch.argmax(raw_logits_f32).item())
        top1_prob = float(probs[top1_id].item())
        was_top1_banned = bool(combined_ban[top1_id].item())
        generated_banned_prob_mass = float(probs[self._generated_mask].sum().item())
        eos_prob = float(probs[self._eos_mask].sum().item())
        total_banned_prob_mass = float(probs[combined_ban].sum().item())

        # Apply exact -inf mask on a cloned score tensor matching model dtype.
        masked_scores = scores.clone()
        masked_scores[0, combined_ban] = float("-inf")

        # Determine exact argmax token on `masked_scores` (bit-identical to greedy `model.generate`).
        chosen_id = int(torch.argmax(masked_scores[0]).item())
        if bool(combined_ban[chosen_id].item()):
            raise AssertionError(
                f"Invariant violated: selected banned token ID {chosen_id} at step {self._step_index}."
            )

        # Compute exact 1-based rank of `chosen_id` in unconstrained logits with argmax tie-breaking.
        chosen_logit = raw_logits_f32[chosen_id]
        higher_or_earlier_tie = (raw_logits_f32 > chosen_logit) | (
            (raw_logits_f32 == chosen_logit) & (self._vocab_arange < chosen_id)
        )
        chosen_rank = int(higher_or_earlier_tie.sum().item()) + 1

        # Decode chosen and blocked top-1 tokens with `skip_special_tokens=False` (Review #1 Issue 1).
        chosen_text = self._token_decoder(chosen_id)
        top1_text = self._token_decoder(top1_id)

        record = StepRecord(
            step=self._step_index,
            token_id=chosen_id,
            token_text=chosen_text,
            token_repr=repr(chosen_text),
            is_special_token=chosen_id in self.special_token_ids,
            unconstrained_top1_id=top1_id,
            unconstrained_top1_text=top1_text,
            unconstrained_top1_prob=top1_prob,
            was_top1_banned=was_top1_banned,
            chosen_prob=float(probs[chosen_id].item()),
            chosen_logprob=float(log_probs[chosen_id].item()),
            chosen_rank=chosen_rank,
            generated_banned_prob_mass=generated_banned_prob_mass,
            eos_prob=eos_prob,
            total_banned_prob_mass=total_banned_prob_mass,
            unique_tokens_so_far=self._num_generated + 1,
        )
        self._step_index += 1
        self.records.append(record)

        # Notify live streaming / checkpoint callback immediately after each token.
        if self._on_step is not None:
            self._on_step(record)

        return masked_scores


class StopFileStoppingCriteria(StoppingCriteria):
    """Halt open-ended generation cleanly when a stop-flag file appears or vocab empties.

    Local explanation:
        Polls `stop_file.exists()` after each generated token (microsecond stat
        call) and also verifies at least one unbanned token remains before the
        next forward pass so `model.generate()` exits cleanly without raising.

    Global context:
        Enables live human/agent observation of open-ended rollouts: watch
        `results/live/<prompt_id>.txt` until sustained complete gibberish is
        confirmed, then touch `results/live/<prompt_id>.stop` to stop cleanly.
    """

    def __init__(
        self,
        *,
        stop_file: Path,
        processor: NeverRepeatGeneratedLogitsProcessor,
    ) -> None:
        """Bind a prompt-specific stop-flag path and active logits processor."""
        self.stop_file = Path(stop_file)
        self.processor = processor
        self.stop_reason: str | None = None

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs: object,
    ) -> bool:
        """Return True to cleanly end `model.generate()` after the current step."""
        # Check for an external graceful stop signal written during live observation.
        if self.stop_file.exists():
            self.stop_reason = "stop_file"
            return True

        # Account for tokens appended to `input_ids` since the last processor sync.
        unsynced = max(0, int(input_ids.shape[1]) - self.processor._synced_len)
        remaining_after_current = self.processor.remaining_valid_tokens() - unsynced
        if remaining_after_current <= 0:
            self.stop_reason = "vocab_exhausted"
            return True

        return False
