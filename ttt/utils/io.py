"""Shared I/O helpers: resume-aware rollout storage + atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, suffix=".tmp"
    )
    try:
        json.dump(obj, tmp, ensure_ascii=False)
        tmp.flush()
        os.fsync(tmp.fileno())
    finally:
        tmp.close()
    os.replace(tmp.name, path)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open() as f:
        return json.load(f)


def append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def problem_dir(run_root: Path, problem_id: str) -> Path:
    # hash-shard so any one directory doesn't blow up
    return run_root / problem_id[:2] / problem_id


def rollout_progress_file(pdir: Path) -> Path:
    return pdir / "progress.json"


def read_progress(pdir: Path) -> dict:
    return load_json(rollout_progress_file(pdir), default={"completed_rollouts": 0}) or {}


def write_progress(pdir: Path, completed: int, total: int) -> None:
    atomic_write_json(
        rollout_progress_file(pdir),
        {"completed_rollouts": completed, "total_rollouts": total},
    )
