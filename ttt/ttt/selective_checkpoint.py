"""Transactional, iteration-boundary checkpoints for selective TTT.

The pointer is the commit marker. A killed writer can leave a newer generation
or trace tail, but readers restore only the pointed-to state. Existing legacy
partial runs are deliberately rejected rather than guessed into a new budget.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import uuid

import numpy as np
import torch


RETRY_EXIT_CODE = 75


def deadline_reached() -> bool:
    value = os.environ.get("TTT_DEADLINE_EPOCH")
    if value is None:
        return False
    deadline = float(value)
    if not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("TTT_DEADLINE_EPOCH must be a positive finite epoch")
    return time.time() >= deadline


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _offset(path):
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        os.fsync(handle.fileno())
    return path.stat().st_size


def _restore_trace(path, offset):
    if type(offset) is not int or offset < 0:
        raise RuntimeError("Invalid committed trace offset")
    if not path.exists():
        if offset:
            raise RuntimeError(f"Missing committed trace: {path}")
        return
    size = path.stat().st_size
    if size < offset:
        raise RuntimeError(f"Committed trace was truncated: {path}")
    if size == offset:
        return
    temporary = path.with_name(path.name + ".trim." + uuid.uuid4().hex)
    try:
        with path.open("rb") as source, temporary.open("wb") as target:
            remaining = offset
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    raise RuntimeError("Trace changed during recovery")
                target.write(block)
                remaining -= len(block)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


class SelectiveCheckpoint:
    def __init__(self, pdir):
        self.pdir = Path(pdir)
        self.root = self.pdir / "checkpoints"
        self.pointer = self.root / "CURRENT.json"
        self.current = None

    def _publish_adapter(self, directory):
        adapter = self.pdir / "adapter"
        if adapter.exists() and not adapter.is_symlink():
            raise RuntimeError("Refusing to replace a legacy adapter directory")
        temporary = self.pdir / (".adapter." + uuid.uuid4().hex)
        try:
            temporary.symlink_to(directory.relative_to(self.pdir), target_is_directory=True)
            os.replace(temporary, adapter)
            _sync_directory(self.pdir)
        finally:
            temporary.unlink(missing_ok=True)

    def recover(self):
        if not self.pointer.exists():
            if any((self.pdir / name).exists() for name in
                   ("train_log.jsonl", "rollouts.jsonl", "optimizer_state.pt", "adapter")):
                raise RuntimeError("Partial legacy state has no transactional checkpoint; refusing a budget restart")
            return None
        try:
            pointer = json.loads(self.pointer.read_text())
            if pointer.get("version") != 1:
                raise ValueError("Unsupported checkpoint pointer version")
            generation = pointer["generation"]
            if not isinstance(generation, str) or not generation.startswith("generation_") or Path(generation).name != generation:
                raise ValueError("Invalid generation name")
            directory = self.root / generation
            state_path = directory / "state.json"
            if _digest(state_path) != pointer["state_sha256"]:
                raise ValueError("Checkpoint metadata checksum mismatch")
            state = json.loads(state_path.read_text())
            if state.get("version") != 1 or type(state["next_iter"]) is not int or state["next_iter"] < 0:
                raise ValueError("Invalid checkpoint cursor")
            if state["next_iter"] != pointer["next_iter"]:
                raise ValueError("Pointer/checkpoint cursor mismatch")
            outcome = state["outcome"]
            if outcome is not None and (
                not isinstance(outcome, dict)
                or outcome.get("iters_used") != state["next_iter"]
                or type(outcome.get("solved")) is not bool
                or type(outcome.get("degraded_stop")) is not bool
                or (outcome["solved"] and outcome["degraded_stop"])
                or not (outcome["solved"] or outcome["degraded_stop"]
                        or outcome["iters_used"] == outcome.get("max_iters"))
            ):
                raise ValueError("Invalid terminal checkpoint outcome")
            files = state["files"]
            if not isinstance(files, dict) or not {"optimizer.pt", "rng.pt", "adapter/adapter_config.json"}.issubset(files):
                raise ValueError("Checkpoint is missing required files")
            if not any(name.startswith("adapter/") and name.endswith((".safetensors", ".bin")) for name in files):
                raise ValueError("Checkpoint is missing adapter weights")
            for relative, digest in files.items():
                relative_path = Path(relative)
                if relative_path.is_absolute() or ".." in relative_path.parts:
                    raise ValueError("Invalid checkpoint payload path")
                if _digest(directory / relative) != digest:
                    raise ValueError(f"Checkpoint payload checksum mismatch: {relative}")
            for name in ("rollouts.jsonl", "train_log.jsonl"):
                _restore_trace(self.pdir / name, state["trace_offsets"][name])
            entropy = self.pdir / "entropy"
            for path in entropy.glob("iter_*__rollout_*.npz"):
                if int(path.name.split("__", 1)[0].split("_", 1)[1]) >= state["next_iter"]:
                    path.unlink()
            self.current = {**state, "directory": directory, "generation": generation}
            self._publish_adapter(directory / "adapter")
            return self.current
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid committed checkpoint; refusing to restart: {error}") from error

    def restore_optimizer_rng(self, optimizer, device):
        if self.current is None:
            raise RuntimeError("Recover a checkpoint before restoring optimizer state")
        directory = self.current["directory"]
        # These are locally written, checksummed checkpoint files, never external inputs.
        optimizer.load_state_dict(torch.load(directory / "optimizer.pt", map_location=device, weights_only=False))
        rng = torch.load(directory / "rng.pt", map_location="cpu", weights_only=False)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.random.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            if not torch.cuda.is_available():
                raise RuntimeError("A CUDA checkpoint requires CUDA to restore its RNG")
            torch.cuda.set_rng_state(rng["cuda"], device=device)

    def restore_auxiliary_state(self, required=False):
        """Restore only the checked payload in the committed generation.

        SDPO calls this with ``required=True`` so a missing EMA teacher cannot
        silently become the current student. Optional callers remain compatible
        with the original adapter/optimizer-only checkpoint format.
        """
        if self.current is None:
            raise RuntimeError("Recover a checkpoint before restoring auxiliary state")
        relative = "auxiliary_state.pt"
        digest = self.current["files"].get(relative)
        if digest is None:
            if required:
                raise RuntimeError("Committed checkpoint is missing required auxiliary state")
            return None
        path = self.current["directory"] / relative
        try:
            if _digest(path) != digest:
                raise RuntimeError("Committed auxiliary state checksum mismatch")
            # Locally written and checksummed, matching optimizer/RNG handling.
            return torch.load(path, map_location="cpu", weights_only=False)
        except (OSError, ValueError, EOFError) as error:
            raise RuntimeError(f"Invalid committed auxiliary state: {error}") from error

    def commit(self, hf, optimizer, *, next_iter, device, train_record=None,
               outcome=None, iteration_started=None, fault=None,
               auxiliary_state=None):
        if type(next_iter) is not int or next_iter < 0:
            raise ValueError("next_iter must be nonnegative")
        expected = 0 if self.current is None else self.current["next_iter"] + 1
        if next_iter != expected:
            raise ValueError("Checkpoints must advance by exactly one iteration")
        if (train_record is None) != (next_iter == 0):
            raise ValueError("Each completed iteration requires its train record")
        if train_record is not None and train_record.get("iter") != next_iter - 1:
            raise ValueError("Train record and checkpoint cursor disagree")
        if (self.current is not None
                and "auxiliary_state.pt" in self.current["files"]
                and auxiliary_state is None):
            raise ValueError("Cannot drop auxiliary state from a continuing checkpoint")
        started = time.perf_counter()
        fault = fault or (lambda stage: None)
        self.root.mkdir(parents=True, exist_ok=True)
        name = f"generation_{next_iter:06d}_{uuid.uuid4().hex}"
        staging = self.root / (name + ".tmp")
        directory = self.root / name
        staging.mkdir()
        (staging / "adapter").mkdir()
        hf.save_pretrained(str(staging / "adapter"))
        fault("adapter_saved")
        torch.save(optimizer.state_dict(), staging / "optimizer.pt")
        fault("optimizer_saved")
        if auxiliary_state is not None:
            torch.save(auxiliary_state, staging / "auxiliary_state.pt")
            fault("auxiliary_saved")
        rng = {"python": random.getstate(), "numpy": np.random.get_state(),
               "torch": torch.random.get_rng_state(),
               "cuda": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None}
        torch.save(rng, staging / "rng.pt")
        files = {}
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
                files[str(path.relative_to(staging))] = _digest(path)
        if train_record is not None:
            timings = train_record.setdefault("timings", {})
            # Includes adapter/optimizer serialization and checksumming. The small
            # final JSON/fsync/pointer publication follows this measured interval.
            timings["checkpoint_seconds"] = time.perf_counter() - started
            if iteration_started is not None:
                timings["iteration_seconds"] = time.perf_counter() - iteration_started
            with (self.pdir / "train_log.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(train_record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        fault("trace_appended")
        state = {"version": 1, "next_iter": next_iter, "outcome": outcome,
                 "files": files, "trace_offsets": {
                     filename: _offset(self.pdir / filename)
                     for filename in ("rollouts.jsonl", "train_log.jsonl")}}
        _atomic_json(staging / "state.json", state)
        _sync_directory(staging / "adapter")
        _sync_directory(staging)
        os.replace(staging, directory)
        _sync_directory(self.root)
        fault("generation_published")
        previous = self.current["generation"] if self.current else None
        _atomic_json(self.pointer, {"version": 1, "generation": name, "previous_generation": previous,
                                   "next_iter": next_iter, "state_sha256": _digest(directory / "state.json")})
        self.current = {**state, "directory": directory, "generation": name}
        fault("pointer_committed")
        self._publish_adapter(directory / "adapter")
        if outcome is not None:
            _atomic_json(self.pdir / "outcome.json", outcome)
        # Retain the current and preceding safe generation; interrupted staging
        # and uncommitted generations can be removed after the pointer is durable.
        for path in self.root.glob("generation_*"):
            if path.name not in (name, previous) and path.is_dir():
                shutil.rmtree(path)
        return self.current

    def restore_outcome(self):
        if self.current is None or self.current["outcome"] is None:
            raise RuntimeError("Checkpoint has no terminal outcome")
        _atomic_json(self.pdir / "outcome.json", self.current["outcome"])
        return self.current["outcome"]
