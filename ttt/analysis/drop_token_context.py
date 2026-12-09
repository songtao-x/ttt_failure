"""Map entropy drop points back to rollout tokens.

This is a close-reading tool for the entropy-drop hypothesis. It samples
rollouts, recomputes token-level entropy from stored top-k logprobs, and writes
small token windows around the detected t* point.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ttt.analysis.entropy import entropy_from_topk
from ttt.utils.io import atomic_write_json


MARK_STYLES = {
    "entropy-drop-top": "background: #fff3a3; color: #111; padding: 0 2px; border-radius: 3px;",
    "entropy-drop-max": "background: #ff9f9f; color: #111; padding: 0 2px; border-radius: 3px;",
    "drop-token": "outline: 2px solid #4dabf7; outline-offset: 1px;",
}


class TokenIdDecoder:
    """Fallback decoder used when a HuggingFace tokenizer is unavailable."""

    def decode(self, token_ids: list[int]) -> str:
        return f"<tok:{token_ids[0]}>"


def _load_tokenizer(run_root: Path, tokenizer_name: str | None, local_files_only: bool):
    if tokenizer_name is None:
        meta_path = run_root / "meta.json"
        if meta_path.exists():
            tokenizer_name = json.loads(meta_path.read_text()).get("model")
    if not tokenizer_name:
        return TokenIdDecoder(), "token-id-fallback"
    try:
        from transformers import AutoTokenizer

        return (
            AutoTokenizer.from_pretrained(
                tokenizer_name,
                trust_remote_code=True,
                local_files_only=local_files_only,
            ),
            tokenizer_name,
        )
    except Exception as exc:  # pragma: no cover - depends on local HF cache/network
        print(
            f"[drop-token] tokenizer load failed for {tokenizer_name}: {exc}; "
            "falling back to token ids",
            file=sys.stderr,
        )
        return TokenIdDecoder(), "token-id-fallback"


def _token_text(tokenizer: Any, token_id: int) -> str:
    try:
        return tokenizer.decode([int(token_id)])
    except Exception:
        return f"<tok:{token_id}>"


def _topk_stats(topk: dict, token_id: int, tokenizer: Any, vocab_size: int) -> dict:
    topk_int = {int(k): float(v) for k, v in topk.items()}
    ent = entropy_from_topk(topk_int, vocab_size=vocab_size)
    sorted_top = sorted(topk_int.items(), key=lambda kv: kv[1], reverse=True)
    chosen_logprob = topk_int.get(int(token_id))
    top1_id, top1_logprob = sorted_top[0] if sorted_top else (int(token_id), 0.0)
    chosen_rank = None
    for rank, (cand_id, _) in enumerate(sorted_top, start=1):
        if cand_id == int(token_id):
            chosen_rank = rank
            break
    return {
        "H_high": float(ent["H_high"]),
        "H_low": float(ent["H_low"]),
        "top1_p": float(ent["top1_p"]),
        "p_head": float(ent.get("p_head", 1.0)),
        "chosen_logprob": float(chosen_logprob) if chosen_logprob is not None else None,
        "chosen_p": float(math.exp(chosen_logprob)) if chosen_logprob is not None else None,
        "chosen_rank_in_topk": chosen_rank,
        "top1_token_id": int(top1_id),
        "top1_token_text": _token_text(tokenizer, int(top1_id)),
        "top1_logprob": float(top1_logprob),
    }


def build_token_context(
    *,
    rollout: dict,
    t_star: int,
    tokenizer: Any,
    vocab_size: int,
    before: int,
    after: int,
    full_context: bool = False,
) -> dict:
    """Return token/logprob/entropy rows around t* for one rollout."""
    token_ids = [int(x) for x in rollout.get("token_ids", [])]
    topks = rollout.get("logprobs_topk", [])
    n = min(len(token_ids), len(topks))
    t_star = max(0, min(int(t_star), max(0, n - 1)))
    if full_context:
        start = 0
        end = n
    else:
        start = max(0, t_star - before)
        end = min(n, t_star + after + 1)

    rows = []
    for pos in range(start, end):
        tid = token_ids[pos]
        phase = "drop" if pos == t_star else ("pre" if pos < t_star else "post")
        rows.append(
            {
                "position": pos,
                "rel_position": pos - t_star,
                "phase": phase,
                "is_tstar": pos == t_star,
                "token_id": tid,
                "token_text": _token_text(tokenizer, tid),
                **_topk_stats(topks[pos], tid, tokenizer, vocab_size),
            }
        )
    annotate_entropy_drop_ranks(rows, top_n=10)

    return {
        "rollout_idx": int(rollout.get("rollout_idx", -1)),
        "seed": rollout.get("seed"),
        "finish_reason": rollout.get("finish_reason"),
        "length": n,
        "t_star": t_star,
        "tstar_rel": float(t_star) / max(1, n),
        "window_start": start,
        "window_end": end,
        "tokens": rows,
        "window_text": "".join(r["token_text"] for r in rows),
    }


def summarize_confident_tokens(token_rows: list[dict], top_n: int = 8) -> dict:
    pre = [r for r in token_rows if r["phase"] == "pre"]
    post = [r for r in token_rows if r["phase"] == "post"]
    drop = [r for r in token_rows if r["phase"] == "drop"]

    def mean(rows: list[dict], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    confident = sorted(
        post,
        key=lambda r: (
            float(r["H_high"]),
            -float(r["top1_p"]),
            abs(int(r.get("rel_position", 0))),
        ),
    )[:top_n]
    return {
        "mean_pre_H_high": mean(pre, "H_high"),
        "mean_drop_H_high": mean(drop, "H_high"),
        "mean_post_H_high": mean(post, "H_high"),
        "mean_pre_top1_p": mean(pre, "top1_p"),
        "mean_drop_top1_p": mean(drop, "top1_p"),
        "mean_post_top1_p": mean(post, "top1_p"),
        "most_confident_post_tokens": [
            {
                "position": r["position"],
                "rel_position": r.get("rel_position"),
                "token_text": r["token_text"],
                "H_high": r["H_high"],
                "top1_p": r["top1_p"],
                "chosen_p": r.get("chosen_p"),
                "chosen_rank_in_topk": r.get("chosen_rank_in_topk"),
            }
            for r in confident
        ],
    }


def annotate_entropy_drop_ranks(token_rows: list[dict], top_n: int = 10) -> None:
    """Annotate rows with H_t - H_{t-1} and rank the largest entropy drops."""
    for i, row in enumerate(token_rows):
        if i == 0:
            row["entropy_delta"] = None
            row["entropy_drop_rank"] = None
            row["is_largest_entropy_drop"] = False
            continue
        prev_h = token_rows[i - 1].get("H_high")
        cur_h = row.get("H_high")
        if prev_h is None or cur_h is None:
            row["entropy_delta"] = None
        else:
            row["entropy_delta"] = float(cur_h) - float(prev_h)
        row["entropy_drop_rank"] = None
        row["is_largest_entropy_drop"] = False

    drops = [
        row for row in token_rows
        if row.get("entropy_delta") is not None and row["entropy_delta"] < 0
    ]
    drops.sort(key=lambda row: (float(row["entropy_delta"]), int(row["position"])))
    for rank, row in enumerate(drops[:top_n], start=1):
        row["entropy_drop_rank"] = rank
        row["is_largest_entropy_drop"] = rank == 1


def render_highlighted_window(token_rows: list[dict]) -> str:
    """Render decoded tokens in reading order with entropy drops highlighted."""
    pieces = []
    for row in token_rows:
        text = html.escape(str(row.get("token_text", "")))
        classes = []
        if row.get("is_largest_entropy_drop"):
            classes.append("entropy-drop-max")
        elif row.get("entropy_drop_rank") is not None:
            classes.append("entropy-drop-top")
        if row.get("is_tstar") or row.get("phase") == "drop":
            classes.append("drop-token")
        if classes:
            class_attr = " ".join(classes)
            style = " ".join(MARK_STYLES[name] for name in classes)
            title_parts = []
            if row.get("entropy_drop_rank") is not None:
                title_parts.append(f"entropy drop rank {row['entropy_drop_rank']}")
            if row.get("entropy_delta") is not None:
                title_parts.append(f"delta_H={row['entropy_delta']:.4f}")
            if row.get("is_tstar") or row.get("phase") == "drop":
                title_parts.append("detected t*")
            title = html.escape("; ".join(title_parts))
            pieces.append(
                f'<mark class="{class_attr}" style="{style}" title="{title}">'
                f"<strong>{text}</strong></mark>"
            )
        else:
            pieces.append(text)
    return "".join(pieces)


def _find_problem_dirs(run_root: Path) -> dict[str, Path]:
    out = {}
    for pmeta in run_root.rglob("problem.json"):
        try:
            meta = json.loads(pmeta.read_text())
        except Exception:
            continue
        out[str(meta.get("id"))] = pmeta.parent
    return out


def _load_problem_metadata(pdir_by_pid: dict[str, Path]) -> dict[str, dict]:
    problems = {}
    for pid, pdir in pdir_by_pid.items():
        pmeta = pdir / "problem.json"
        if not pmeta.exists():
            continue
        try:
            meta = json.loads(pmeta.read_text())
        except Exception:
            continue
        problems[str(pid)] = {
            "problem": meta.get("problem"),
            "gold_answer": meta.get("gold_answer"),
            "dataset": meta.get("dataset"),
        }
    return problems


def _load_hypothesis_candidates(run_root: Path) -> list[dict]:
    path = run_root / "hypothesis" / "per_rollout.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    out = []
    for label in ("correct", "incorrect"):
        for row in data.get(label, []):
            if "pid" not in row or "rollout_idx" not in row or "t_star" not in row:
                continue
            out.append(
                {
                    "pid": str(row["pid"]),
                    "rollout_idx": int(row["rollout_idx"]),
                    "label": label,
                    "t_star": int(row["t_star"]),
                    "method": row.get("method"),
                    "drop_z": row.get("drop_z"),
                    "source": "hypothesis/per_rollout.json",
                }
            )
    return out


def _load_changepoint_candidates(run_root: Path) -> list[dict]:
    path = run_root / "change_points" / "rollouts.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return [
        {
            "pid": str(row["problem_id"]),
            "rollout_idx": int(row["rollout_idx"]),
            "label": "unknown",
            "t_star": int(row["t_star"]),
            "method": row.get("method"),
            "drop_z": row.get("drop_z"),
            "source": "change_points/rollouts.json",
        }
        for row in data
    ]


def select_candidates(
    candidates: list[dict],
    *,
    problem_ids: list[str] | None,
    num_problems: int,
    rollouts_per_problem: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for cand in candidates:
        grouped[str(cand["pid"])].append(cand)

    if problem_ids:
        pids = [str(pid) for pid in problem_ids if str(pid) in grouped]
    else:
        both_label = [
            pid for pid, rows in grouped.items()
            if {"correct", "incorrect"}.issubset({r["label"] for r in rows})
        ]
        pids = sorted(both_label or grouped.keys(), key=_sortable_pid)[:num_problems]

    selected = []
    for pid in pids:
        rows_by_label: dict[str, list[dict]] = defaultdict(list)
        for row in grouped[pid]:
            rows_by_label[row["label"]].append(row)
        for rows in rows_by_label.values():
            rng.shuffle(rows)

        pid_selected = []
        labels = [label for label in ("correct", "incorrect", "unknown") if rows_by_label[label]]
        while len(pid_selected) < rollouts_per_problem and labels:
            made_progress = False
            for label in labels:
                if rows_by_label[label] and len(pid_selected) < rollouts_per_problem:
                    pid_selected.append(rows_by_label[label].pop())
                    made_progress = True
            if not made_progress:
                break
        selected.extend(pid_selected)
    return selected


def _load_selected_rollouts(pdir: Path, rollout_indices: set[int]) -> dict[int, dict]:
    rfile = pdir / "rollouts.jsonl"
    found = {}
    if not rfile.exists():
        return found
    with rfile.open() as f:
        for line in f:
            row = json.loads(line)
            ridx = int(row.get("rollout_idx", -1))
            if ridx in rollout_indices:
                found[ridx] = row
                if len(found) == len(rollout_indices):
                    break
    return found


def _fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _sortable_pid(pid: str):
    return (0, int(pid)) if str(pid).isdigit() else (1, str(pid))


def _top_entropy_drop_rows(tokens: list[dict], top_n: int = 10) -> list[dict]:
    return sorted(
        [tok for tok in tokens if tok.get("entropy_drop_rank") is not None],
        key=lambda tok: int(tok["entropy_drop_rank"]),
    )[:top_n]


def _write_markdown(path: Path, payload: dict) -> None:
    lines = [
        "# Drop-Point Token Context",
        "",
        f"Run: `{payload['run_root']}`",
        f"Tokenizer: `{payload['tokenizer']}`",
        f"Contexts: `{len(payload['contexts'])}`",
        "",
        "<style>",
        ".drop-window { white-space: pre-wrap; line-height: 1.45; padding: 12px; border: 1px solid #ddd; border-radius: 6px; }",
        ".entropy-drop-top { background: #fff3a3; color: #111; padding: 0 2px; border-radius: 3px; }",
        ".entropy-drop-max { background: #ff9f9f; color: #111; padding: 0 2px; border-radius: 3px; }",
        ".drop-token { outline: 2px solid #4dabf7; outline-offset: 1px; }",
        "</style>",
        "",
        "**Highlight legend:** yellow = top 10 entropy drops in this rollout; red = largest entropy drop; blue outline = detector t* token.",
        "",
        "## Aggregate Confident Post-Drop Tokens",
        "",
        "| token | count | mean H_high | mean top1_p |",
        "|---|---:|---:|---:|",
    ]
    for row in payload["aggregate"]["confident_post_token_counts"]:
        token = row["token_text"].replace("\n", "\\n")
        lines.append(
            f"| `{token}` | {row['count']} | "
            f"{_fmt_float(row['mean_H_high'])} | {_fmt_float(row['mean_top1_p'])} |"
        )
    lines.extend(["", "## Problems And Rollouts", ""])

    contexts_by_pid: dict[str, list[dict]] = defaultdict(list)
    for ctx in payload["contexts"]:
        contexts_by_pid[str(ctx["pid"])].append(ctx)

    problems = payload.get("problems", {})
    for pid in sorted(contexts_by_pid, key=_sortable_pid):
        problem = problems.get(str(pid), {})
        lines.extend([f"## Problem {pid}", ""])
        if problem.get("dataset"):
            lines.append(f"Dataset: `{problem['dataset']}`")
            lines.append("")
        if problem.get("problem"):
            lines.extend(["**Problem statement**", "", problem["problem"], ""])
        if problem.get("gold_answer") is not None:
            lines.extend([f"Gold answer: `{problem['gold_answer']}`", ""])

        for ctx in sorted(contexts_by_pid[pid], key=lambda c: (c["label"], c["rollout_idx"])):
            lines.extend(
                [
                    f"### Rollout {ctx['rollout_idx']} / {ctx['label']}",
                    "",
                    (
                        f"- detector t*: `{ctx['t_star']}` / length `{ctx['length']}` "
                        f"({ctx['tstar_rel']:.3f}); method `{ctx.get('method')}`; "
                        f"drop_z `{_fmt_float(ctx.get('drop_z'))}`"
                    ),
                    (
                        f"- mean H pre/drop/post: "
                        f"`{_fmt_float(ctx['summary']['mean_pre_H_high'])}` / "
                        f"`{_fmt_float(ctx['summary']['mean_drop_H_high'])}` / "
                        f"`{_fmt_float(ctx['summary']['mean_post_H_high'])}`"
                    ),
                    (
                        f"- mean top1_p pre/drop/post: "
                        f"`{_fmt_float(ctx['summary']['mean_pre_top1_p'])}` / "
                        f"`{_fmt_float(ctx['summary']['mean_drop_top1_p'])}` / "
                        f"`{_fmt_float(ctx['summary']['mean_post_top1_p'])}`"
                    ),
                    "",
                    "**Complete rollout with entropy-drop highlights**",
                    "",
                    '<pre class="drop-window">',
                    render_highlighted_window(ctx["tokens"]),
                    "</pre>",
                    "",
                    "**Top 10 Entropy-Dropping Tokens**",
                    "",
                    "| rank | pos | rel to t* | token | H_prev | H | delta_H | top1_p |",
                    "|---:|---:|---:|---|---:|---:|---:|---:|",
                ]
            )
            for tok in _top_entropy_drop_rows(ctx["tokens"], top_n=10):
                token = tok["token_text"].replace("\n", "\\n")
                h_prev = None
                pos = int(tok["position"])
                window_start = int(ctx.get("window_start", 0))
                if pos > 0 and pos - window_start - 1 >= 0:
                    prev_i = pos - window_start - 1
                    if prev_i < len(ctx["tokens"]):
                        h_prev = ctx["tokens"][prev_i].get("H_high")
                token_label = f"**`{token}`**" if tok.get("is_largest_entropy_drop") else f"`{token}`"
                lines.append(
                    f"| {tok['entropy_drop_rank']} | {tok['position']} | "
                    f"{tok['rel_position']} | {token_label} | "
                    f"{_fmt_float(h_prev)} | {_fmt_float(tok['H_high'])} | "
                    f"{_fmt_float(tok['entropy_delta'])} | {_fmt_float(tok['top1_p'])} |"
                )
            lines.append("")

            if not payload.get("window", {}).get("full_context"):
                lines.extend([
                    "**Token Window Details**",
                    "",
                    "| rel | pos | phase | token | H_high | top1_p | chosen_p | rank |",
                    "|---:|---:|---|---|---:|---:|---:|---:|",
                ])
                for tok in ctx["tokens"]:
                    token = tok["token_text"].replace("\n", "\\n")
                    marker = "**drop**" if tok.get("is_tstar") else tok["phase"]
                    lines.append(
                        f"| {tok['rel_position']} | {tok['position']} | {marker} | "
                        f"`{token}` | {_fmt_float(tok['H_high'])} | "
                        f"{_fmt_float(tok['top1_p'])} | {_fmt_float(tok['chosen_p'])} | "
                        f"{tok['chosen_rank_in_topk'] or ''} |"
                    )
                lines.append("")
    path.write_text("\n".join(lines))


def _write_html(path: Path, markdown_text: str, title: str) -> None:
    """Write a standalone browser-viewable copy.

    This intentionally keeps the markdown-ish source mostly intact because the
    important part for this report is the inline HTML highlighting inside
    preformatted rollout blocks.
    """
    body = html.escape(markdown_text, quote=False)
    for tag in ["mark", "strong", "pre", "style"]:
        body = body.replace(f"&lt;{tag}", f"<{tag}")
        body = body.replace(f"&lt;/{tag}&gt;", f"</{tag}>")
    body = body.replace("&gt;", ">")
    path.write_text(
        "\n".join(
            [
                "<!doctype html>",
                '<html lang="en">',
                "<head>",
                '<meta charset="utf-8">',
                f"<title>{html.escape(title)}</title>",
                "<style>",
                "body { font-family: system-ui, sans-serif; max-width: 1100px; margin: 32px auto; line-height: 1.5; padding: 0 20px; }",
                ".markdown-lite { white-space: pre-wrap; }",
                "pre { overflow-x: auto; }",
                "table { border-collapse: collapse; margin: 12px 0 24px; }",
                "th, td { border: 1px solid #ddd; padding: 4px 8px; }",
                "</style>",
                "</head>",
                "<body>",
                f'<div class="markdown-lite">{body}</div>',
                "</body>",
                "</html>",
            ]
        )
    )


def build_payload(
    *,
    run_root: Path,
    selected: list[dict],
    tokenizer: Any,
    tokenizer_name: str,
    vocab_size: int,
    before: int,
    after: int,
    full_context: bool,
) -> dict:
    pdir_by_pid = _find_problem_dirs(run_root)
    selected_by_pid: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        selected_by_pid[str(row["pid"])].append(row)

    contexts = []
    for pid, rows in selected_by_pid.items():
        pdir = pdir_by_pid.get(pid)
        if not pdir:
            continue
        raw = _load_selected_rollouts(pdir, {int(r["rollout_idx"]) for r in rows})
        for row in rows:
            rollout = raw.get(int(row["rollout_idx"]))
            if rollout is None:
                continue
            ctx = build_token_context(
                rollout=rollout,
                t_star=int(row["t_star"]),
                tokenizer=tokenizer,
                vocab_size=vocab_size,
                before=before,
                after=after,
                full_context=full_context,
            )
            ctx.update(row)
            ctx["summary"] = summarize_confident_tokens(ctx["tokens"])
            contexts.append(ctx)

    aggregate_counter: dict[str, list[dict]] = defaultdict(list)
    for ctx in contexts:
        for tok in ctx["summary"]["most_confident_post_tokens"]:
            aggregate_counter[tok["token_text"]].append(tok)

    aggregate_rows = []
    for token_text, rows in aggregate_counter.items():
        aggregate_rows.append(
            {
                "token_text": token_text,
                "count": len(rows),
                "mean_H_high": float(np.mean([r["H_high"] for r in rows])),
                "mean_top1_p": float(np.mean([r["top1_p"] for r in rows])),
            }
        )
    aggregate_rows.sort(key=lambda r: (-r["count"], r["mean_H_high"], r["token_text"]))

    return {
        "run_root": str(run_root),
        "tokenizer": tokenizer_name,
        "vocab_size": vocab_size,
        "window": {"before": before, "after": after, "full_context": full_context},
        "contexts": contexts,
        "problems": _load_problem_metadata(pdir_by_pid),
        "aggregate": {
            "confident_post_token_counts": aggregate_rows[:30],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--problem-ids", nargs="*", default=None)
    ap.add_argument("--num-problems", type=int, default=5)
    ap.add_argument("--rollouts-per-problem", type=int, default=5)
    ap.add_argument("--before", type=int, default=16)
    ap.add_argument("--after", type=int, default=32)
    ap.add_argument("--full-context", action="store_true",
                    help="render each selected rollout from first generated token to last")
    ap.add_argument("--vocab-size", type=int, default=152064)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir) if args.out_dir else (run_root / "drop_token_context")
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = _load_hypothesis_candidates(run_root)
    if not candidates:
        candidates = _load_changepoint_candidates(run_root)
    if not candidates:
        print("[drop-token] no hypothesis/per_rollout.json or change_points/rollouts.json found", file=sys.stderr)
        return 1

    selected = select_candidates(
        candidates,
        problem_ids=args.problem_ids,
        num_problems=args.num_problems,
        rollouts_per_problem=args.rollouts_per_problem,
        seed=args.seed,
    )
    tokenizer, tokenizer_name = _load_tokenizer(run_root, args.tokenizer, args.local_files_only)
    payload = build_payload(
        run_root=run_root,
        selected=selected,
        tokenizer=tokenizer,
        tokenizer_name=tokenizer_name,
        vocab_size=args.vocab_size,
        before=args.before,
        after=args.after,
        full_context=args.full_context,
    )
    atomic_write_json(out_dir / "drop_token_context.json", payload)
    md_path = out_dir / "drop_token_context.md"
    html_path = out_dir / "drop_token_context.html"
    _write_markdown(md_path, payload)
    _write_html(html_path, md_path.read_text(), title="Drop Token Context")
    print(f"[drop-token] selected={len(selected)} contexts={len(payload['contexts'])}")
    print(f"[drop-token] wrote {md_path}")
    print(f"[drop-token] wrote {html_path}")
    print(f"[drop-token] wrote {out_dir / 'drop_token_context.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
