"""vLLM V1 logits processor: forces EOS after `\\boxed{` count exceeds threshold.

vLLM 0.11.x defaults to the V1 engine, which disallows per-request
`SamplingParams.logits_processors`. The supported mechanism is an
**engine-level** `LogitsProcessor` plugin: one shared instance per
`LLM`, batched, with per-request state maintained internally and
configured via `SamplingParams.extra_args`.

Usage
~~~~~
1. Construct the LLM with the processor class registered:

    from ttt.sampling.stop_on_boxed_loop import BoxedLoopStopper, EXTRA_ARG_KEY

    llm = LLM(
        model=...,
        logits_processors=[BoxedLoopStopper],     # CLASS, not instance
        ...
    )

2. Per-request enable via SamplingParams.extra_args:

    SamplingParams(
        ...,
        extra_args={EXTRA_ARG_KEY: 10},           # threshold; omit to disable
    )

Behavior: a request enters the "stop" state once the running count of
``\\boxed{`` occurrences in its generated text exceeds the threshold.
Subsequent forward passes force EOS for that request by zeroing all
logits except ``eos_token_id`` at the request's batch slot. Requests
without the extra-arg are unaffected (no probability change at all).

Detection is incremental: we maintain a per-request scan cursor over
the request's running ``output_tok_ids`` (kept as a reference per the
V1 ``AddedRequest`` contract). On each forward, only the new tokens are
decoded and the trailing ``len(PATTERN)-1`` characters are carried
across calls so a pattern straddling token-decode boundaries is still
counted exactly once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from transformers import AutoTokenizer

from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

if TYPE_CHECKING:
    from vllm import SamplingParams
    from vllm.config import VllmConfig


PATTERN = "\\boxed{"
CARRY_LEN = len(PATTERN) - 1
EXTRA_ARG_KEY = "boxed_loop_threshold"


def _read_threshold(sp: "SamplingParams") -> int | None:
    """Return per-request threshold from sp.extra_args, or None if disabled."""
    extra = getattr(sp, "extra_args", None) or {}
    return extra.get(EXTRA_ARG_KEY)


class BoxedLoopStopper(LogitsProcessor):
    """Force EOS once `\\boxed{` count in generated text exceeds threshold."""

    @classmethod
    def validate_params(cls, sampling_params: "SamplingParams") -> None:
        t = _read_threshold(sampling_params)
        if t is None:
            return
        if not isinstance(t, int) or t < 0:
            raise ValueError(
                f"{EXTRA_ARG_KEY} must be a non-negative int; got {t!r}")

    def __init__(self, vllm_config: "VllmConfig", device: torch.device,
                 is_pin_memory: bool) -> None:
        self._device = device
        model_id = vllm_config.model_config.model
        # Tokenizer for incremental detokenization. One copy per engine
        # (this class is instantiated once per LLM).
        self._tok = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True)
        # EOS preference: chat-end token (<|im_end|>) if it exists, else
        # the model's regular EOS. Both terminate the sequence in vLLM.
        im_end_id = self._tok.convert_tokens_to_ids("<|im_end|>")
        if (isinstance(im_end_id, int)
                and im_end_id != self._tok.unk_token_id):
            self._eos_id = int(im_end_id)
        else:
            eos = self._tok.eos_token_id
            if eos is None:
                raise RuntimeError(
                    "tokenizer has no eos_token_id and no <|im_end|> token; "
                    "cannot force end-of-sequence")
            self._eos_id = int(eos)
        # Per-batch-slot state. Key: batch index (int). Value: dict with
        # 'enabled', 'count', 'scan_pos', 'carry', 'threshold',
        # 'output_tok_ids' (reference).
        self._state: dict[int, dict] = {}

    def is_argmax_invariant(self) -> bool:
        # We force the EOS token, which changes the argmax → NOT invariant.
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if batch_update is None:
            return
        # Order per vLLM docs: removed → added → moved.
        for idx in batch_update.removed:
            self._state.pop(idx, None)
        for entry in batch_update.added:
            # AddedRequest = (index, sampling_params, prompt_tok_ids, output_tok_ids)
            idx, sp, _prompt_ids, output_tok_ids = entry
            threshold = _read_threshold(sp)
            if threshold is None:
                # Request didn't opt in. Mark disabled (no per-step work).
                self._state[idx] = {"enabled": False}
                continue
            self._state[idx] = {
                "enabled": True,
                "count": 0,
                "scan_pos": 0,
                "carry": "",
                "threshold": int(threshold),
                "output_tok_ids": output_tok_ids,  # reference, not copy
            }
        for entry in batch_update.moved:
            idx1, idx2, direction = entry
            if direction == MoveDirectionality.SWAP:
                s1 = self._state.get(idx1)
                s2 = self._state.get(idx2)
                if s1 is not None:
                    self._state[idx2] = s1
                else:
                    self._state.pop(idx2, None)
                if s2 is not None:
                    self._state[idx1] = s2
                else:
                    self._state.pop(idx1, None)
            else:
                # UNIDIRECTIONAL: move idx1 → idx2 (overwrites idx2)
                s = self._state.pop(idx1, None)
                if s is not None:
                    self._state[idx2] = s
                else:
                    self._state.pop(idx2, None)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        # logits shape: [batch_size, vocab_size]
        # For each enabled request: scan new tokens, update count, force
        # EOS if over threshold.
        for idx, state in self._state.items():
            if not state.get("enabled"):
                continue
            output_tok_ids = state["output_tok_ids"]
            n_tokens = len(output_tok_ids)
            if n_tokens > state["scan_pos"]:
                new_tokens = output_tok_ids[state["scan_pos"]:]
                new_text = self._tok.decode(
                    new_tokens, skip_special_tokens=False)
                scan_text = state["carry"] + new_text
                state["count"] += scan_text.count(PATTERN)
                state["carry"] = (
                    scan_text[-CARRY_LEN:] if CARRY_LEN else "")
                state["scan_pos"] = n_tokens
            if state["count"] > state["threshold"]:
                # Mask every logit at this batch slot, pin EOS at 0.
                logits[idx, :] = float("-inf")
                logits[idx, self._eos_id] = 0.0
        return logits
