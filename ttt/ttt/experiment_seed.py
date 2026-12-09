"""Stable per-problem adapter seeds without perturbing rollout RNG streams."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from numbers import Integral
import os
from typing import Iterator

import torch


@torch.no_grad()
def initial_state_provenance(
    model, prompt_token_ids, *, model_path, initialization_seed,
    sampling, prompt_format, environment=None,
) -> dict:
    """Fingerprint actual fresh LoRA weights and prompt without exposing them.

    Parameters are processed by sorted name, one CPU tensor at a time. Hash
    records contain length-delimited name/dtype/shape metadata and raw bytes;
    a uint8 view supports BF16 without converting its numerical values. Only
    trainable LoRA parameters are included, never the large frozen backbone.
    This function neither draws random values nor modifies model state.
    """
    digest = hashlib.sha256()
    tensor_count = byte_count = b_count = 0
    b_max = None
    for name, parameter in sorted(model.named_parameters(), key=lambda pair: pair[0]):
        if not parameter.requires_grad or "lora_" not in name:
            continue
        tensor = parameter.detach().to(device="cpu").contiguous()
        header = json.dumps(
            {"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
        tensor_count += 1
        byte_count += len(raw)
        if "lora_B" in name:
            b_count += 1
            current = float(tensor.float().abs().max().item()) if tensor.numel() else 0.0
            b_max = current if b_max is None else max(b_max, current)
    prompt_bytes = json.dumps(list(prompt_token_ids), separators=(",", ":")).encode("utf-8")
    env = os.environ if environment is None else environment
    return {
        "schema_version": 1,
        "adapter_sha256": digest.hexdigest(),
        "adapter_num_tensors": tensor_count,
        "adapter_num_bytes": byte_count,
        "num_lora_B_tensors": b_count,
        "max_abs_lora_B": b_max,
        "prompt_token_ids_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "model": str(model_path),
        "problem_seed": int(initialization_seed),
        "sampling": dict(sampling),
        "prompt_format": prompt_format,
        "environment": {
            name: env.get(name)
            for name in ("VLLM_ENABLE_V1_MULTIPROCESSING", "PYTHONHASHSEED")
        },
    }


def problem_seed(base_seed: int, problem_id: str) -> int:
    """Hash ``<decimal base seed>:<UTF-8 problem id>`` into ``[0, 2**63)``.

    The encoding and SHA256 digest are stable across processes, Python hash
    seeds, and machines. The fixed integer prefix makes the encoding
    unambiguous even when the problem identifier contains colons.
    """
    if isinstance(base_seed, bool) or not isinstance(base_seed, Integral):
        raise ValueError("base_seed must be an integer in [0, 2**63)")
    if not 0 <= base_seed < 2**63:
        raise ValueError("base_seed must be an integer in [0, 2**63)")
    if not isinstance(problem_id, str):
        raise ValueError("problem_id must be a string")
    payload = f"{int(base_seed)}:{problem_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big") % (2**63)


@contextmanager
def seeded_adapter_initialization(
    base_seed: int,
    problem_id: str,
    device: torch.device | str,
) -> Iterator[int]:
    """Temporarily seed CPU and the requested CUDA device for adapter reset.

    The caller's original states are restored even if initialization raises.
    Other CUDA devices are neither reseeded nor included in RNG snapshots.
    CPU-only use never queries or initializes CUDA. This context does not
    manage Python/NumPy RNGs, which the adapter reset path does not use.
    """
    seed = problem_seed(base_seed, problem_id)
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("adapter initialization supports CPU or CUDA devices")
    cuda_index = None
    devices = []
    if device.type == "cuda":
        cuda_index = device.index if device.index is not None else torch.cuda.current_device()
        devices = [cuda_index]
    with torch.random.fork_rng(devices=devices):
        # torch.manual_seed would also seed every CUDA device; use only the
        # explicit generators covered by this context's saved RNG states.
        torch.random.default_generator.manual_seed(seed)
        if cuda_index is not None:
            torch.cuda.default_generators[cuda_index].manual_seed(seed)
        yield seed
