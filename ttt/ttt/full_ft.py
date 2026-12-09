"""Full-parameter (no-LoRA) test-time-training driver.

Shared back-end for the `--full-finetune` mode of `run_ttt_uc_kl_flatten` and
`run_ttt_uc_kl_smo`. Same until-correct loop as the LoRA path, but:

  * the policy is the full Qwen3-4B, FSDP2-sharded across all 4 GPUs (no PEFT);
  * the KL reference is a *separate frozen* full model (also FSDP2-sharded),
    replacing the LoRA-only `hf.disable_adapter()` trick;
  * vLLM is co-located in the same ranks via `distributed_executor_backend=
    "external_launcher"`, so the per-iter policy is pushed into the engine
    in-process with `llm.apply_model(m.load_weights(...))` (no LoRARequest);
  * GPU memory is time-shared between trainer and sampler with vLLM
    sleep/wake (`enable_sleep_mode=True`);
  * checkpointing is one rolling DCP snapshot per problem, saved every
    `CKPT_EVERY` iters and overwritten in place (coarse resume granularity).

Launch model: this module is meant to be run under
``torchrun --nproc_per_node=4`` (1 rank == 1 GPU). All ranks execute the same
control flow in lockstep (SPMD); generation outputs are identical across ranks
and only rank 0 writes artifacts to disk. Collective ops (FSDP all-gather, DCP
save, vLLM apply_model) must be hit by every rank.

NOTE: this path cannot be exercised on a login node (needs 4 GPUs). Expect a
cluster smoke pass; the fragile pieces are the vLLM `load_weights` collective
and FSDP/vLLM co-location memory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForCausalLM, AutoTokenizer

from ttt.analysis.entropy import entropy_from_topk
from ttt.data.loaders import load_problems
from ttt.sampling.grade import _grade_one
from ttt.utils.degradation import iteration_degraded
from ttt.utils.io import append_jsonl, atomic_write_json
from ttt.ttt.nl_loss import kl_loss, nl_flatten_loss, nl_smo_loss
from ttt.ttt.eval_pass import (
    compute_training_metrics_from_rollouts,
    run_post_eval_adaptive,
    write_local_batch_summary,
    write_per_problem_summary,
    write_run_eval_summary,
)

CKPT_EVERY = 8  # save a rolling full checkpoint every N iters


# --------------------------------------------------------------------------- #
# distributed helpers
# --------------------------------------------------------------------------- #
def dist_init() -> tuple[int, int, int]:
    """Init the torchrun process group. Returns (rank, world_size, local_rank)."""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank


def is_main() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


# --------------------------------------------------------------------------- #
# batch / entropy helpers (self-contained copies of the LoRA-path utilities so
# this module has no import cycle with the run_* modules that dispatch into it)
# --------------------------------------------------------------------------- #
def _build_batch(failed, prompt_ids, max_seq_len, device) -> dict:
    seqs, masks = [], []
    P = len(prompt_ids)
    for r in failed:
        comp = list(r["token_ids"])
        if P + len(comp) <= max_seq_len:
            toks = prompt_ids + comp
            m = [0.0] * P + [1.0] * len(comp)
        elif P < max_seq_len:
            keep = max_seq_len - P
            comp = comp[-keep:]
            toks = prompt_ids + comp
            m = [0.0] * P + [1.0] * len(comp)
        else:
            full = prompt_ids + comp
            fullm = [0.0] * P + [1.0] * len(comp)
            toks = full[-max_seq_len:]
            m = fullm[-max_seq_len:]
        seqs.append(toks)
        masks.append(m)
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.zeros(B, max_len, dtype=torch.long)
    attn = torch.zeros(B, max_len, dtype=torch.long)
    mask = torch.zeros(B, max_len, dtype=torch.float32)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        L = len(s)
        ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attn[i, :L] = 1
        mask[i, :L] = torch.tensor(m, dtype=torch.float32)
    return {
        "input_ids": ids.to(device),
        "attention_mask": attn.to(device),
        "mask": mask.to(device),
        "weights": torch.ones(B, dtype=torch.float32, device=device),
    }


def _entropy_series(logprobs_topk, vocab_size):
    T = len(logprobs_topk)
    Hs_low = np.zeros(T, dtype=np.float16)
    Hs_high = np.zeros(T, dtype=np.float16)
    top1_p = np.zeros(T, dtype=np.float16)
    for i, tk in enumerate(logprobs_topk):
        r = entropy_from_topk(tk, vocab_size=vocab_size)
        Hs_low[i] = r["H_low"]
        Hs_high[i] = r["H_high"]
        top1_p[i] = r["top1_p"]
    return Hs_low, Hs_high, top1_p


# --------------------------------------------------------------------------- #
# FSDP2 model build + per-iter weight sync into the co-located vLLM engine
# --------------------------------------------------------------------------- #
def build_fsdp_model(model_name: str, bf16: bool, grad_ckpt: bool,
                     trainable: bool, device: torch.device):
    """Load a HF causal LM and FSDP2-shard it across the world.

    ``trainable=False`` is used for the frozen KL reference (no grads, eval).
    The model is moved to ``device`` before sharding so buffers (e.g. rotary
    caches) land on GPU; ``fully_shard`` then shards params in place.
    """
    dtype = torch.bfloat16 if bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, trust_remote_code=True,
    )
    if trainable and grad_ckpt:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = model.to(device)
    mp = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
    # shard each decoder layer, then the root module
    for layer in model.model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model


def _iter_full_named_tensors(model):
    """Yield (hf_param_name, full bf16 tensor) for every policy parameter.

    FSDP2 keeps original FQNs; ``.full_tensor()`` all-gathers each DTensor
    shard to the full tensor (collective — every rank must iterate in step).
    HF grad-checkpointing does not rename params, so names match what vLLM's
    ``load_weights`` expects.
    """
    for name, p in model.named_parameters():
        t = p.data
        if hasattr(t, "full_tensor"):  # DTensor (FSDP2-sharded)
            t = t.full_tensor()
        yield name, t.detach().to(torch.bfloat16)


def sync_weights_to_vllm(llm, model) -> None:
    """Push the current FSDP policy weights into the resident vLLM engine.

    Runs in-process on every rank (external_launcher), so the all-gather inside
    the generator and vLLM's per-rank TP re-sharding line up. vLLM must be awake.
    """
    def _load(vmodel):
        vmodel.load_weights(_iter_full_named_tensors(model))
    llm.apply_model(_load)


def vllm_wake(llm) -> None:
    """Wake the vLLM engine, first returning PyTorch-cached blocks to the driver.

    The FSDP trainer and vLLM use *separate* GPU allocators (PyTorch caching
    allocator vs vLLM's CuMemAllocator). Across iters the trainer's cache grows
    and hoards freed physical pages, so vLLM's ``wake_up`` (which cuMemCreate/Map
    its pool) hits OOM even though logical memory is free. Emptying the PyTorch
    cache first releases those pages. (Same fix verl uses for FSDP+vLLM sleep.)
    """
    torch.cuda.empty_cache()
    llm.wake_up()


def vllm_sleep(llm, level: int = 1) -> None:
    """Sleep the vLLM engine and release its freed pages back to the driver."""
    llm.sleep(level=level)
    torch.cuda.empty_cache()


def save_base_ckpt(policy, base_dir: Path) -> None:
    """Save the pristine base policy once, as a sharded DCP checkpoint.

    Written collectively by all ranks to a node-local path (same node hosts all
    ranks). ``reset_policy_to_base`` reloads it per problem. We use the *sharded*
    DCP API (no full_state_dict) so every rank handles its own shard — this
    avoids every failure mode hit by the param-copy / full-state-dict resets
    (rank0-only capture, "no DeviceMesh" broadcast, mixed DTensor/plain copy,
    and the tied-embedding shard-vs-full shape mismatch).
    """
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions, get_model_state_dict,
    )
    msd = get_model_state_dict(policy, options=StateDictOptions(cpu_offload=True))
    dcp.save({"model": msd}, checkpoint_id=str(base_dir))
    barrier()


def reset_policy_to_base(policy, base_dir: Path) -> None:
    """Reset the FSDP policy back to the pristine base weights (per problem)."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions, get_model_state_dict, set_model_state_dict,
    )
    msd = get_model_state_dict(policy, options=StateDictOptions(cpu_offload=True))
    state = {"model": msd}
    dcp.load(state, checkpoint_id=str(base_dir))
    set_model_state_dict(
        policy, state["model"], options=StateDictOptions(cpu_offload=True))


# --------------------------------------------------------------------------- #
# rolling per-problem checkpoint (DCP, single dir, overwrite in place)
# --------------------------------------------------------------------------- #
def save_rolling_ckpt(model, optimizer, ckpt_dir: Path, it: int) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions, get_state_dict,
    )
    msd, osd = get_state_dict(
        model, optimizer, options=StateDictOptions(cpu_offload=True))
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    if is_main() and tmp.exists():
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    barrier()
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(tmp))
    barrier()
    if is_main():
        import shutil
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        os.replace(tmp, ckpt_dir)
        (ckpt_dir / "iter.json").write_text(json.dumps({"iter": it}))
    barrier()


def load_rolling_ckpt(model, optimizer, ckpt_dir: Path) -> Optional[int]:
    """Load a rolling ckpt into (model, optimizer). Returns the saved iter."""
    meta = ckpt_dir / "iter.json"
    if not meta.exists():
        return None
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions, get_state_dict, set_state_dict,
    )
    msd, osd = get_state_dict(
        model, optimizer, options=StateDictOptions(cpu_offload=True))
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=str(ckpt_dir))
    set_state_dict(
        model, optimizer,
        model_state_dict=state["model"], optim_state_dict=state["optim"],
        options=StateDictOptions(cpu_offload=True),
    )
    try:
        return int(json.loads(meta.read_text())["iter"])
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# loss / update step
# --------------------------------------------------------------------------- #
def _full_ft_update(
    policy, ref, optimizer, prompt_ids, failed, max_seq_len, micro_batch,
    loss_kind, alpha, beta, nl_alpha, prob_clip, max_grad_norm,
    kl_weight, kl_chunk, device,
) -> dict:
    policy.train()
    if not failed:
        policy.eval()
        return {"loss": 0.0, "nl": 0.0, "ce": 0.0, "kl": 0.0}

    optimizer.zero_grad(set_to_none=True)
    total_loss = total_nl = total_ce = total_kl = 0.0
    total_items = len(failed)

    for start in range(0, len(failed), micro_batch):
        mb_failed = failed[start:start + micro_batch]
        batch = _build_batch(mb_failed, prompt_ids, max_seq_len, device)

        if kl_weight > 0.0:
            with torch.no_grad():
                ref_out = ref(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                ref_logits = ref_out.logits[:, :-1, :].detach()
        else:
            ref_logits = None

        out = policy(input_ids=batch["input_ids"],
                     attention_mask=batch["attention_mask"])
        pol_logits = out.logits[:, :-1, :]
        labels = batch["input_ids"][:, 1:]
        mask = batch["mask"][:, 1:]

        if loss_kind == "smo":
            nl_val, info = nl_smo_loss(
                pol_logits, labels, mask, batch["weights"],
                alpha=alpha, prob_clip=prob_clip,
            )
        else:  # nl_flatten (base / uniform alpha presets)
            nl_val, info = nl_flatten_loss(
                pol_logits, labels, mask, batch["weights"],
                alpha=alpha, beta=beta, nl_alpha=nl_alpha, prob_clip=prob_clip,
            )
        if kl_weight > 0.0:
            kl_val, _ = kl_loss(
                pol_logits, ref_logits, mask, batch["weights"],
                chunk_size=kl_chunk,
            )
        else:
            kl_val = torch.zeros((), device=device)

        loss = nl_val + kl_weight * kl_val
        mb_weight = len(mb_failed) / total_items
        (loss * mb_weight).backward()

        total_loss += float(loss.item()) * len(mb_failed)
        # nl_flatten exposes nl_mean/ce_mean; nl_smo exposes ul_mean_masked.
        total_nl += float(info.get("nl_mean", info.get("ul_mean_masked", 0.0))) * len(mb_failed)
        total_ce += float(info.get("ce_mean", 0.0)) * len(mb_failed)
        total_kl += float(kl_val.item()) * len(mb_failed)
        del ref_logits, pol_logits, out

    # FSDP2 (fully_shard) has no module-level clip_grad_norm_; the functional
    # API handles DTensor-sharded grads (computes the global norm over the mesh).
    torch.nn.utils.clip_grad_norm_(
        [p for p in policy.parameters() if p.requires_grad], max_norm=max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    policy.eval()
    return {
        "loss": total_loss / total_items,
        "nl": total_nl / total_items,
        "ce": total_ce / total_items,
        "kl": total_kl / total_items,
    }


# --------------------------------------------------------------------------- #
# main driver
# --------------------------------------------------------------------------- #
def run_full_ft(args, cfg, *, loss_kind: str, alpha: float, beta: float,
                nl_alpha: float, kl_weight: float, kl_chunk: int,
                tag: str) -> int:
    """Full-parameter until-correct TTT over the selected problems.

    ``loss_kind`` is "flatten" or "smo". The caller (run_ttt_uc_kl_flatten /
    run_ttt_uc_kl_smo) resolves loss hyper-params and the run meta, then hands
    off here.
    """
    rank, world, local_rank = dist_init()
    device = torch.device(f"cuda:{local_rank}")
    scfg = cfg["sampling"]
    ocfg = cfg["optim"]
    max_new = int(scfg["max_new_tokens"])
    seed_base = int(scfg["seed_base"])
    logprobs_top_k = int(scfg["logprobs_top_k"])
    k = int(cfg["loop"]["k"])
    max_iters = int(cfg["loop"]["max_iters"])
    micro_batch = int(ocfg["micro_batch_size"])
    max_seq_len = int(ocfg["max_seq_len"])
    prob_clip = float((cfg.get("nl_loss") or {}).get("prob_clip", 1e-6))
    max_grad_norm = float(ocfg["max_grad_norm"])

    eval_cfg = cfg.get("eval", {}) or {}
    eval_enabled = bool(eval_cfg.get("enabled", False))
    max_eval_samples = int(eval_cfg.get("max_eval_samples", 1024))
    eval_batch_size = int(eval_cfg.get("eval_batch_size", 16))
    local_batch_size = int(eval_cfg.get("local_batch_size", 4))
    eval_seed_base = int(eval_cfg.get("seed_base", 500000))
    eval_seed_stride = max(2000, max_eval_samples + 100)

    run_root = Path(__file__).resolve().parents[2] / "runs" / args.run_name
    if is_main():
        run_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(run_root / "meta.json", {
            "pipeline": ("until_correct_kl_smo_fullft" if loss_kind == "smo"
                         else "until_correct_kl_flatten_fullft"),
            "model": args.model, "dataset": args.dataset,
            "k": k, "max_iters": max_iters, "full_finetune": True,
            "world_size": world, "ckpt_every": CKPT_EVERY,
            "sampling": scfg,
            "nl_loss": {
                "variant": "nl_smo" if loss_kind == "smo" else "nl_flatten",
                "alpha": alpha, "beta": beta, "nl_alpha": nl_alpha,
            },
            "kl_loss": {"weight": kl_weight, "chunk_size": kl_chunk},
            "optim": ocfg,
        })
    barrier()

    # ---- build the frozen KL reference (once; never changes) -------------
    ref = build_fsdp_model(
        args.model, bf16=ocfg["bf16"], grad_ckpt=False, trainable=False,
        device=device)
    # The trainable policy is (re)built FRESH from the instruct model at the
    # start of every problem (see loop), so each problem is an independent TTT
    # run from pristine weights. We deliberately do NOT reset a reused model
    # in place: resetting a tied-embedding FSDP2 model proved unreliable, and a
    # fresh build is the exact path that already works for the first problem.
    policy = None
    optimizer = None

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    stop_token_ids = None
    if args.prompt_format in ("qwen_chat", "olmo_chat"):
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id != tok.unk_token_id:
            stop_token_ids = [im_end_id]

    # ---- co-located vLLM engine (external_launcher; sleep/wake) -----------
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest  # only for the post-eval signature
    from ttt.sampling.stop_on_boxed_loop import BoxedLoopStopper, EXTRA_ARG_KEY
    llm = LLM(
        model=args.model,
        dtype=scfg["dtype"],
        gpu_memory_utilization=scfg["gpu_memory_utilization"],
        max_model_len=scfg["max_model_len"],
        max_num_seqs=scfg.get("max_num_seqs", 16),
        max_num_batched_tokens=scfg.get("max_num_batched_tokens", 8192),
        tensor_parallel_size=world,
        distributed_executor_backend="external_launcher",
        enable_sleep_mode=True,
        enable_lora=False,
        logits_processors=[BoxedLoopStopper],
    )
    vllm_sleep(llm)
    vocab_size = ref.config.vocab_size

    def _log(msg):
        if is_main():
            print(f"[full-ft:{tag}] {msg}", flush=True)

    problems = _problems_to_process(args)
    _log(f"world={world} will process {len(problems)} problems "
         f"(loss={loss_kind} alpha={alpha} beta={beta} nl_alpha={nl_alpha} "
         f"kl={kl_weight})")
    if not problems:
        return 0

    batch_buffer: list[dict] = []
    batch_idx = 0

    for p_idx, prob in enumerate(problems):
        pid = prob["id"]
        pdir = run_root / pid
        entropy_dir = pdir / "entropy"
        ckpt_dir = pdir / "ckpt"
        if is_main():
            pdir.mkdir(parents=True, exist_ok=True)
            entropy_dir.mkdir(exist_ok=True)
            atomic_write_json(pdir / "problem.json", prob)
        barrier()
        done_file = pdir / "DONE"
        if done_file.exists():
            _log(f"skip pid={pid} (already DONE)")
            continue

        rollouts_file = pdir / "rollouts.jsonl"
        train_log_file = pdir / "train_log.jsonl"

        # ---- fresh policy from the instruct model (independent per problem) --
        # Free the previous problem's policy/optimizer, then rebuild from the
        # base instruct weights. vLLM is asleep here, so the GPU has room.
        if policy is not None:
            del optimizer
            del policy
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        policy = build_fsdp_model(
            args.model, bf16=ocfg["bf16"],
            grad_ckpt=ocfg.get("grad_checkpointing", True),
            trainable=True, device=device)
        optimizer = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=float(ocfg["lr"]), weight_decay=float(ocfg["weight_decay"]),
        )
        resume_iter = 0
        if ckpt_dir.exists():
            saved = load_rolling_ckpt(policy, optimizer, ckpt_dir)
            if saved is not None:
                resume_iter = saved + 1
                _log(f"pid={pid} resume from rolling ckpt @ iter {resume_iter}")
                if is_main():
                    _trim_after(rollouts_file, train_log_file, entropy_dir, resume_iter)
                barrier()
        if resume_iter == 0 and is_main():
            _clean(rollouts_file, train_log_file, entropy_dir)
        barrier()

        prompt_ids = tok(prob["problem"], add_special_tokens=True)["input_ids"]
        _log(f"({p_idx + 1}/{len(problems)}) pid={pid} start@{resume_iter}")

        solved = degraded_stop = False
        iters_used = resume_iter
        for it in range(resume_iter, max_iters):
            iters_used = it + 1
            # sync current policy into vLLM and sample k rollouts
            vllm_wake(llm)
            sync_weights_to_vllm(llm, policy)
            params_list = [SamplingParams(
                n=1, temperature=scfg["temperature"], top_p=scfg["top_p"],
                top_k=scfg["top_k"], max_tokens=max_new, logprobs=logprobs_top_k,
                seed=seed_base + it * k + i, stop_token_ids=stop_token_ids,
                extra_args={EXTRA_ARG_KEY: 10},
            ) for i in range(k)]
            outputs = llm.generate([prob["problem"]] * k, params_list,
                                   use_tqdm=False)
            vllm_sleep(llm)

            step_grades, step_H_mean, step_top1 = [], [], []
            step_texts, step_n_tokens, failed_rollouts = [], [], []
            for i, out in enumerate(outputs):
                o = out.outputs[0]
                rollout_idx = it * k + i
                step_logprobs = []
                if o.logprobs:
                    for s in o.logprobs:
                        step_logprobs.append(
                            {int(tid): float(lp.logprob) for tid, lp in s.items()})
                H_low, H_high, top1 = _entropy_series(step_logprobs, vocab_size)
                if is_main():
                    np.savez_compressed(
                        entropy_dir / f"iter_{it}__rollout_{rollout_idx}.npz",
                        H_low=H_low, H_high=H_high, top1_p=top1)
                grade = _grade_one(o.text, prob["gold_answer"], dataset=args.dataset)
                H_mean = float(H_high.mean()) if H_high.size else 0.0
                top1_mean = float(top1.mean()) if top1.size else 0.0
                if is_main():
                    append_jsonl(rollouts_file, {
                        "iter": it, "rollout_idx": rollout_idx,
                        "seed": seed_base + it * k + i, "text": o.text,
                        "finish_reason": o.finish_reason,
                        "grade": 1 if grade else 0, "H_high_mean": H_mean,
                        "top1_p_mean": top1_mean, "n_tokens": len(o.token_ids),
                    })
                step_grades.append(1 if grade else 0)
                step_H_mean.append(H_mean)
                step_top1.append(top1_mean)
                step_texts.append(o.text or "")
                step_n_tokens.append(len(o.token_ids))
                if not grade:
                    failed_rollouts.append({"token_ids": list(o.token_ids)})

            # decisions are deterministic & identical on every rank
            if any(g == 1 for g in step_grades):
                if is_main():
                    append_jsonl(train_log_file, {
                        "iter": it, "n_sampled": k, "n_correct": sum(step_grades),
                        "n_failed": k - sum(step_grades), "stopped": True,
                        "rollout_grades": step_grades,
                        "rollout_H_high_mean": step_H_mean,
                        "rollout_top1_p_mean": step_top1,
                    })
                _log(f"pid={pid} iter {it + 1}: {sum(step_grades)}/{k} correct")
                solved = True
                break

            iter_degraded, deg_flags = iteration_degraded(
                step_texts, rollout_n_tokens=step_n_tokens)
            if iter_degraded:
                if is_main():
                    append_jsonl(train_log_file, {
                        "iter": it, "n_sampled": k, "n_correct": 0, "n_failed": k,
                        "stopped": True, "stop_reason": "degraded",
                        "rollout_grades": step_grades,
                        "rollout_degraded": deg_flags,
                    })
                _log(f"pid={pid} iter {it + 1}: degraded — early stop")
                degraded_stop = True
                break

            losses = _full_ft_update(
                policy, ref, optimizer, prompt_ids, failed_rollouts,
                max_seq_len, micro_batch, loss_kind,
                alpha, beta, nl_alpha, prob_clip, max_grad_norm,
                kl_weight, kl_chunk, device)

            if (it + 1) % CKPT_EVERY == 0:
                save_rolling_ckpt(policy, optimizer, ckpt_dir, it)
            if is_main():
                append_jsonl(train_log_file, {
                    "iter": it, "n_sampled": k, "n_correct": 0, "n_failed": k,
                    "loss": losses["loss"], "loss_nl": losses["nl"],
                    "loss_ce": losses["ce"], "loss_kl": losses["kl"],
                    "alpha": alpha, "beta": beta, "nl_alpha": nl_alpha,
                    "kl_weight": kl_weight, "stopped": False,
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                })
            _log(f"pid={pid} iter {it + 1}/{max_iters} all wrong "
                 f"loss={losses['loss']:.4f} kl={losses['kl']:.4f}")

        if is_main():
            atomic_write_json(pdir / "outcome.json", {
                "pid": pid, "solved": solved, "degraded_stop": degraded_stop,
                "iters_used": iters_used, "max_iters": max_iters, "k": k,
                "alpha": alpha, "beta": beta, "nl_alpha": nl_alpha,
                "kl_weight": kl_weight, "full_finetune": True,
            })
        barrier()

        # ---- post-eval (resident vLLM weights == solving policy) ----------
        if eval_enabled and not degraded_stop:
            vllm_wake(llm)
            # weights already resident from the last sync at the solving iter;
            # for a non-solved problem, re-sync the final policy.
            if not solved:
                sync_weights_to_vllm(llm, policy)
            problem_seed = eval_seed_base + p_idx * eval_seed_stride
            post_metrics = _post_eval_full(
                llm, SamplingParams, LoRARequest, prob, pdir, scfg,
                max_eval_samples, eval_batch_size, problem_seed,
                args.dataset, stop_token_ids)
            vllm_sleep(llm)
            if is_main():
                train_metrics = compute_training_metrics_from_rollouts(rollouts_file)
                n_updates = (iters_used - 1) if solved else iters_used
                ttt_meta = {
                    "iters_used": iters_used, "max_iters": max_iters, "k": k,
                    "solved": int(solved), "n_updates": n_updates,
                    "alpha": alpha, "beta": beta, "nl_alpha": nl_alpha,
                    "kl_weight": kl_weight, "full_finetune": True,
                }
                summary = write_per_problem_summary(
                    pdir, train_metrics, post_metrics, ttt_meta, base=None)
                _log(f"pid={pid} train_solved={train_metrics['solve_train']} "
                     f"post_solved={post_metrics['solve']} "
                     f"post_fci={post_metrics['first_correct_idx']}")
                batch_buffer.append(summary)
                if len(batch_buffer) >= local_batch_size:
                    write_local_batch_summary(run_root, batch_idx, batch_buffer)
                    batch_idx += 1
                    batch_buffer = []
            barrier()

        if is_main():
            done_file.write_text("done\n")
        barrier()

    if eval_enabled and is_main():
        if batch_buffer:
            write_local_batch_summary(run_root, batch_idx, batch_buffer)
        write_run_eval_summary(run_root)
    barrier()
    _log("all done")
    return 0


def _post_eval_full(llm, SamplingParams, LoRARequest, prob, pdir, scfg,
                    max_samples, eval_batch_size, seed_base, dataset,
                    stop_token_ids) -> dict:
    """No-adapter post-eval. All ranks generate in lockstep; rank0 writes.

    Outputs and grading are deterministic across ranks, so the counters and the
    while-loop control flow stay identical on every rank without broadcasting.
    Writes are guarded to rank0 to avoid concurrent appends.
    """
    prompt = prob["problem"]
    gold = prob["gold_answer"]
    out_file = pdir / "post_eval.jsonl"
    n_done = 0
    first_correct_idx = None
    n_correct = 0
    n_tokens_all: list[int] = []

    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            idx = int(r.get("rollout_idx", n_done))
            n_done = max(n_done, idx + 1)
            n_tokens_all.append(int(r.get("n_tokens", 0)))
            if int(r.get("grade", 0)) == 1:
                n_correct += 1
                if first_correct_idx is None:
                    first_correct_idx = idx + 1
        if first_correct_idx is not None or n_done >= max_samples:
            return _post_metrics(n_done, max_samples, first_correct_idx,
                                 n_correct, n_tokens_all)

    while n_done < max_samples and first_correct_idx is None:
        batch_n = min(eval_batch_size, max_samples - n_done)
        params_list = [SamplingParams(
            n=1, temperature=scfg["temperature"], top_p=scfg["top_p"],
            top_k=scfg["top_k"], max_tokens=scfg["max_new_tokens"],
            seed=seed_base + n_done + i, stop_token_ids=stop_token_ids,
        ) for i in range(batch_n)]
        outputs = llm.generate([prompt] * batch_n, params_list, use_tqdm=False)
        for i, out in enumerate(outputs):
            o = out.outputs[0]
            grade = 1 if _grade_one(o.text, gold, dataset=dataset) else 0
            n_tokens_all.append(len(o.token_ids))
            if is_main():
                append_jsonl(out_file, {
                    "rollout_idx": n_done + i, "seed": seed_base + n_done + i,
                    "text": o.text, "n_tokens": len(o.token_ids),
                    "finish_reason": o.finish_reason, "grade": grade,
                })
            if grade == 1:
                n_correct += 1
                if first_correct_idx is None:
                    first_correct_idx = n_done + i + 1
        n_done += batch_n
    return _post_metrics(n_done, max_samples, first_correct_idx, n_correct,
                         n_tokens_all)


def _post_metrics(n_done, max_samples, fci, n_correct, n_tokens_all) -> dict:
    return {
        "tag": "post", "n_samples_taken": n_done, "max_samples": max_samples,
        "first_correct_idx": fci, "n_correct": n_correct,
        "solve": 1 if fci is not None else 0,
        "mean_n_tokens": float(np.mean(n_tokens_all)) if n_tokens_all else 0.0,
    }


# --------------------------------------------------------------------------- #
# resume bookkeeping (rank0 only)
# --------------------------------------------------------------------------- #
def _clean(rollouts_file, train_log_file, entropy_dir) -> None:
    for path in (rollouts_file, train_log_file):
        if path.exists():
            path.unlink()
    for path in entropy_dir.glob("iter_*__rollout_*.npz"):
        path.unlink()


def _trim_after(rollouts_file, train_log_file, entropy_dir, resume_iter) -> None:
    """Drop rollouts/entropy/train_log entries at iter >= resume_iter."""
    import re
    for f in (rollouts_file, train_log_file):
        if f.exists():
            kept = []
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if int(r.get("iter", -1)) < resume_iter:
                    kept.append(line)
            f.write_text("".join(s + "\n" for s in kept))
    for path in entropy_dir.glob("iter_*__rollout_*.npz"):
        m = re.match(r"iter_(\d+)__rollout_", path.name)
        if m and int(m.group(1)) >= resume_iter:
            path.unlink()


def _problems_to_process(args) -> list[dict]:
    problems = load_problems(args.dataset, prompt_format=args.prompt_format)
    if args.problem_ids:
        pid_set = set(args.problem_ids)
        problems = [p for p in problems if p["id"] in pid_set]
    end = args.end if args.end is not None else len(problems)
    problems = problems[args.start:end]
    if args.problem_limit:
        problems = problems[:args.problem_limit]
    return problems
