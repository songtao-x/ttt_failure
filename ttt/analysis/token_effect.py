"""Which tokens did TTT change most? (base vs base+adapter, same context).

For each problem we teacher-force the SAME token sequence (raw problem prompt +
a stored rollout completion) through:
  - base   = the policy with LoRA adapters OFF  (hf.disable_adapter())
  - ttt    = the policy with that problem's LoRA adapter ON

mirroring exactly the train-time reference trick in run_ttt_uc_kl_flatten.py.
Per completion token we record the shift in the next-token distribution:
  - kl      = KL(p_ttt || p_base)            (how much mass moved)
  - dH      = H(p_ttt) - H(p_base)           (did TTT sharpen / flatten here)
  - dlogp   = logp_ttt(realized) - logp_base(realized)

then aggregate by the realized (decoded) token string. Tokens with the largest
mean KL are the ones TTT reshaped most. Per-problem (the adapter is per-problem)
and pooled.

GPU. One base model in memory; the adapter is swapped per problem.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ttt.utils.io import atomic_write_json


def _select_rollouts(pdir: Path, bucket: str, late_iters: int,
                     only_incorrect: bool, max_rollouts: int) -> list[dict]:
    rf = pdir / "rollouts.jsonl"
    rows = []
    if not rf.exists():
        return rows
    with rf.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if int(r.get("iter", -1)) < 0:
                continue
            if only_incorrect and int(r.get("grade", 0)) == 1:
                continue
            if r.get("text"):
                rows.append(r)
    if not rows:
        return rows
    iters = [int(r["iter"]) for r in rows]
    max_iter = max(iters)
    if bucket == "base":
        sel = [r for r in rows if int(r["iter"]) == 0]
    else:  # ttt / late
        sel = [r for r in rows if int(r["iter"]) > max_iter - late_iters]
    return sel[:max_rollouts]


@torch.no_grad()
def _token_shift(hf, prompt_ids: list[int], comp_ids: list[int],
                 max_seq_len: int, device) -> dict | None:
    """Return per-completion-token kl/dH/dlogp + the realized comp token ids."""
    P = len(prompt_ids)
    if P >= max_seq_len:
        return None
    keep = max_seq_len - P
    comp = comp_ids[-keep:] if len(comp_ids) > keep else comp_ids
    if not comp:
        return None
    ids = torch.tensor([prompt_ids + comp], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    L = ids.shape[1]
    Lc = len(comp)
    pred_slice = slice(P - 1, L - 1)  # logits predicting positions P..L-1
    labels = ids[:, P:L]              # [1, Lc]

    with hf.disable_adapter():
        base_logits = hf(input_ids=ids, attention_mask=attn).logits[:, pred_slice, :]
    ttt_logits = hf(input_ids=ids, attention_mask=attn).logits[:, pred_slice, :]

    # Chunk the fp32 softmax/KL over the sequence dim: materializing
    # log_softmax over the full vocab for the whole completion at once is
    # ~Lc*V*4 bytes *several tensors -> OOM on long completions.
    lab = labels[0]                                          # [Lc]
    kl_c, Hb_c, Ht_c, dlp_c = [], [], [], []
    CH = 1024
    for s in range(0, Lc, CH):
        bl = base_logits[0, s:s + CH].float()
        tl = ttt_logits[0, s:s + CH].float()
        logp_b = F.log_softmax(bl, dim=-1)
        logp_t = F.log_softmax(tl, dim=-1)
        p_t = logp_t.exp()
        kl_c.append((p_t * (logp_t - logp_b)).sum(-1))
        Hb_c.append(-(logp_b.exp() * logp_b).sum(-1))
        Ht_c.append(-(p_t * logp_t).sum(-1))
        lc = lab[s:s + CH, None]
        dlp_c.append((logp_t.gather(-1, lc) - logp_b.gather(-1, lc))[:, 0])
    kl = torch.cat(kl_c); H_b = torch.cat(Hb_c)
    H_t = torch.cat(Ht_c); dlogp = torch.cat(dlp_c)
    return {
        "comp_ids": comp,
        "kl": kl.cpu().numpy(),
        "H_base": H_b.cpu().numpy(),
        "H_ttt": H_t.cpu().numpy(),
        "dH": (H_t - H_b).cpu().numpy(),
        "dlogp": dlogp.cpu().numpy(),
        "Lc": Lc,
    }


def analyze_problem(hf, tok, pdir: Path, problem_text: str, rollouts: list[dict],
                    max_seq_len: int, device) -> dict:
    prompt_ids = tok(problem_text, add_special_tokens=True)["input_ids"]
    by_token: dict[str, dict] = defaultdict(
        lambda: {"kl": 0.0, "H_base": 0.0, "H_ttt": 0.0, "dH": 0.0, "dlogp": 0.0, "n": 0})
    n_tok = 0
    kl_sum = dH_sum = 0.0
    for r in rollouts:
        comp_ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        out = _token_shift(hf, prompt_ids, comp_ids, max_seq_len, device)
        if out is None:
            continue
        for tid, kl, hb, ht, dH, dlp in zip(
                out["comp_ids"], out["kl"], out["H_base"], out["H_ttt"],
                out["dH"], out["dlogp"]):
            tstr = tok.decode([int(tid)])
            b = by_token[tstr]
            b["kl"] += float(kl); b["H_base"] += float(hb); b["H_ttt"] += float(ht)
            b["dH"] += float(dH); b["dlogp"] += float(dlp); b["n"] += 1
            kl_sum += float(kl); dH_sum += float(dH); n_tok += 1
    return {
        "pid": pdir.name,
        "n_rollouts_used": len(rollouts),
        "n_tokens": n_tok,
        "mean_kl": kl_sum / max(1, n_tok),
        "mean_dH": dH_sum / max(1, n_tok),
        "by_token": dict(by_token),
    }


def _top_tokens(by_token: dict[str, dict], min_count: int, top_n: int) -> list[dict]:
    rows = []
    for tstr, b in by_token.items():
        if b["n"] < min_count:
            continue
        rows.append({
            "token": tstr,
            "count": b["n"],
            "mean_kl": b["kl"] / b["n"],
            "total_kl": b["kl"],
            "mean_dH": b["dH"] / b["n"],
            "mean_dlogp": b["dlogp"] / b["n"],
        })
    rows.sort(key=lambda x: -x["mean_kl"])
    return rows[:top_n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, help="a tune__* run with per-pid adapters")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--pids", nargs="*", default=None)
    ap.add_argument("--bucket", choices=["ttt", "base"], default="ttt",
                    help="which rollouts to use as contexts (ttt=late iters)")
    ap.add_argument("--late-iters", type=int, default=3)
    ap.add_argument("--only-incorrect", action="store_true")
    ap.add_argument("--max-rollouts", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--top-n", type=int, default=60)
    ap.add_argument("--save-min-count", type=int, default=5,
                    help="persist full per-token table for tokens with >= this count")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--local-files-only", action="store_true", default=True)
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_root = Path(args.run_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    dtype = getattr(torch, args.dtype)

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True,
                                        local_files_only=args.local_files_only)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, trust_remote_code=True,
        local_files_only=args.local_files_only).to(device).eval()

    pdirs = sorted(d for d in run_root.iterdir()
                   if d.is_dir() and not d.name.startswith(".")
                   and (d / "adapter").exists() and (d / "rollouts.jsonl").exists())
    if args.pids:
        want = set(args.pids)
        pdirs = [d for d in pdirs if d.name in want]

    peft_model = None
    per_problem = []
    pooled: dict[str, dict] = defaultdict(
        lambda: {"kl": 0.0, "H_base": 0.0, "H_ttt": 0.0, "dH": 0.0, "dlogp": 0.0, "n": 0})

    for pdir in pdirs:
        rollouts = _select_rollouts(pdir, args.bucket, args.late_iters,
                                    args.only_incorrect, args.max_rollouts)
        if not rollouts:
            print(f"[{pdir.name}] no rollouts; skip", flush=True)
            continue
        try:
            ptext = json.loads((pdir / "problem.json").read_text()).get("problem", "")
        except Exception:
            ptext = ""
        if not ptext:
            print(f"[{pdir.name}] no problem text; skip", flush=True)
            continue

        adapter_dir = str(pdir / "adapter")
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, adapter_dir, adapter_name="ttt")
        else:
            if "ttt" in peft_model.peft_config:
                peft_model.delete_adapter("ttt")
            peft_model.load_adapter(adapter_dir, adapter_name="ttt")
        peft_model.set_adapter("ttt")
        peft_model.eval()

        res = analyze_problem(peft_model, tok, pdir, ptext, rollouts,
                              args.max_seq_len, device)
        for tstr, b in res.pop("by_token").items():
            pb = pooled[tstr]
            pb["kl"] += b["kl"]; pb["H_base"] += b["H_base"]; pb["H_ttt"] += b["H_ttt"]
            pb["dH"] += b["dH"]; pb["dlogp"] += b["dlogp"]; pb["n"] += b["n"]
        per_problem.append(res)
        print(f"[{pdir.name}] n_tok={res['n_tokens']} mean_kl={res['mean_kl']:.4f} "
              f"mean_dH={res['mean_dH']:+.4f}", flush=True)

    top = _top_tokens(pooled, args.min_count, args.top_n)
    # full per-token table (for downstream KL-vs-entropy correlation)
    all_tokens = {t: {"count": b["n"], "mean_kl": b["kl"] / b["n"],
                      "mean_H_base": b["H_base"] / b["n"],
                      "mean_H_ttt": b["H_ttt"] / b["n"],
                      "mean_dH": b["dH"] / b["n"], "mean_dlogp": b["dlogp"] / b["n"]}
                  for t, b in pooled.items() if b["n"] >= args.save_min_count}
    payload = {
        "run_root": str(run_root),
        "base_model": args.base_model,
        "config": {"bucket": args.bucket, "late_iters": args.late_iters,
                   "only_incorrect": args.only_incorrect,
                   "max_rollouts": args.max_rollouts, "max_seq_len": args.max_seq_len},
        "n_problems": len(per_problem),
        "overall_mean_kl": float(np.mean([p["mean_kl"] for p in per_problem]))
        if per_problem else None,
        "top_tokens_by_mean_kl": top,
        "all_tokens": all_tokens,
        "per_problem": per_problem,
    }
    atomic_write_json(out_dir / "token_effect.json", payload)

    md = ["# Tokens most reshaped by TTT (KL(p_ttt || p_base), same context)", "",
          f"run: `{run_root.name}`  |  problems: {payload['n_problems']}  |  "
          f"bucket: {args.bucket}  |  overall mean KL: "
          f"{payload['overall_mean_kl']:.4f}" if payload['overall_mean_kl'] else "",
          "", f"Top {len(top)} realized tokens by mean KL (min count {args.min_count}). "
          "dH>0 = TTT flattened the distribution at that token; "
          "dlogp = change in log-prob of the realized token.", "",
          "| token | count | mean KL | total KL | mean dH | mean dlogp |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in top:
        t = r["token"].replace("\n", "\\n").replace("|", "\\|")
        md.append(f"| `{t}` | {r['count']} | {r['mean_kl']:.4f} | {r['total_kl']:.1f} | "
                  f"{r['mean_dH']:+.4f} | {r['mean_dlogp']:+.4f} |")
    (out_dir / "token_effect.md").write_text("\n".join(md) + "\n")
    print(f"[done] wrote {out_dir/'token_effect.json'} and .md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
