"""Download math eval datasets to datasets/<name>/ as HF arrow files.

Each entry: (hf_id, config, split, local_dir). Uses datasets.load_dataset(...).save_to_disk(...).
GPQA is gated; if it fails, run `huggingface-cli login` and rerun with --only gpqa_diamond.

A few datasets (LiveCodeBench) ship as plain jsonl in the repo because their
script loader is no longer supported by recent `datasets` releases. For those
we use a direct hf_hub_download path keyed off `download_kind: "jsonl"`.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from datasets import Dataset, load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "datasets"

SPEC: list[dict] = [
    {"name": "aime_2024",       "hf_id": "HuggingFaceH4/aime_2024", "config": None,            "split": "train"},
    {"name": "aime_2025",       "hf_id": "opencompass/AIME2025",    "config": "AIME2025-I",    "split": "test"},
    {"name": "aime_2025_ii",    "hf_id": "opencompass/AIME2025",    "config": "AIME2025-II",   "split": "test"},
    {"name": "math_500",        "hf_id": "HuggingFaceH4/MATH-500",  "config": None,            "split": "test"},
    {"name": "gsm8k",           "hf_id": "openai/gsm8k",            "config": "main",          "split": "test"},
    {"name": "minerva",         "hf_id": "math-ai/minervamath",     "config": None,            "split": "test"},
    {"name": "gpqa_diamond",    "hf_id": "Idavidrein/gpqa",         "config": "gpqa_diamond",  "split": "train"},
    {"name": "olympiad_bench",  "hf_id": "Hothan/OlympiadBench",    "config": "OE_TO_maths_en_COMP", "split": "train"},
    {"name": "aime_2026",       "hf_id": "MathArena/aime_2026",     "config": None,            "split": "train"},
    {"name": "hmmt_feb_2025",   "hf_id": "MathArena/hmmt_feb_2025", "config": None,            "split": "train"},
    # Code datasets.
    # LiveCodeBench v5: jsonl release at the dataset root (test5.jsonl).
    # The script-based loader was deprecated by `datasets` >=3, so we grab
    # the file directly via huggingface_hub and rebuild a Dataset.
    {"name": "livecodebench_v5", "hf_id": "livecodebench/code_generation_lite",
     "download_kind": "jsonl", "filename": "test5.jsonl"},
    # LiveCodeBench v1: the original Jain et al. 2024 release (~400 problems,
    # 2023-05..2024-03) at the dataset root (test.jsonl). Same schema as v5;
    # used to test the version-mismatch hypothesis vs our v5-delta (test5.jsonl).
    {"name": "livecodebench_v1", "hf_id": "livecodebench/code_generation_lite",
     "download_kind": "jsonl", "filename": "test.jsonl"},
    {"name": "humaneval_plus",   "hf_id": "evalplus/humanevalplus",
     "config": None, "split": "test"},
    {"name": "codeforces",       "hf_id": "open-r1/codeforces",
     "config": None, "split": "train"},
]


def _download_jsonl(entry: dict) -> "Dataset":
    """Pull a single jsonl from a dataset repo and rebuild as a Dataset."""
    import json as _json
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id=entry["hf_id"], filename=entry["filename"], repo_type="dataset",
    )
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(_json.loads(line))
    return Dataset.from_list(rows)


def download_one(entry: dict) -> tuple[str, str]:
    out_dir = DATA_ROOT / entry["name"]
    if (out_dir / "dataset_info.json").exists():
        return entry["name"], "skip (already present)"
    if entry.get("download_kind") == "jsonl":
        ds = _download_jsonl(entry)
    else:
        extra = entry.get("load_kwargs", {}) or {}
        ds = load_dataset(entry["hf_id"], entry["config"], split=entry["split"], **extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))
    return entry["name"], f"ok ({len(ds)} rows)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="download only these names")
    args = ap.parse_args()

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    status: list[tuple[str, str]] = []
    failed = 0
    for entry in SPEC:
        if args.only and entry["name"] not in args.only:
            continue
        try:
            status.append(download_one(entry))
        except Exception as e:
            failed += 1
            traceback.print_exc()
            status.append((entry["name"], f"FAIL: {type(e).__name__}: {e}"))

    print("\n=== download summary ===")
    for name, msg in status:
        print(f"  {name:20s} {msg}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
