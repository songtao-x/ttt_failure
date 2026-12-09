"""Causal-prefix training for the opt-in selective negative objectives.

The caller supplies a PEFT model with a frozen base and an optimizer for its
trainable adapters. Selection uses the same deterministic, pre-update policy
as the loss; KL always covers every retained generated position.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from numbers import Real

import torch

from ttt.ttt.selective_loss import (
    build_selective_gate,
    selective_kl_loss,
    selective_negative_loss,
    selected_token_log_probs,
)
from ttt.ttt.smo_explore_loss import (
    smo_explore_gate_settings,
    smo_explore_negative_loss,
)


def _positive_feedback(value) -> bool:
    if isinstance(value, Mapping):
        return any(
            _positive_feedback(value[key])
            for key in ("correct", "is_correct", "grade", "score", "reward")
            if key in value
        )
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "correct", "success", "passed"}
    return isinstance(value, Real) and value > 0


def _prepare_rows(failed, prompt_ids, max_seq_len):
    prompt = list(prompt_ids)
    if not prompt:
        raise ValueError("Selective updates require a nonempty original prompt.")
    if len(prompt) >= max_seq_len:
        raise ValueError(
            "Selective updates require max_seq_len greater than the original "
            "prompt length; the full prompt and at least one generated token must fit."
        )
    capacity = max_seq_len - len(prompt)
    rows = []
    counts = {
        "input_rollouts": len(failed),
        "retained_rollouts": 0,
        "empty_rollouts": 0,
        "truncated_rollouts": 0,
        "original_generation_tokens": 0,
        "retained_generation_tokens": 0,
        "dropped_generation_tokens": 0,
    }
    for index, record in enumerate(failed):
        if any(
            _positive_feedback(record[key])
            for key in ("correct", "is_correct", "grade")
            if key in record
        ):
            raise ValueError("Selective negative updates cannot include successful rollouts.")
        completion = list(record["token_ids"])
        counts["original_generation_tokens"] += len(completion)
        if not completion:
            counts["empty_rollouts"] += 1
            continue
        retained = completion[:capacity]
        counts["retained_rollouts"] += 1
        counts["truncated_rollouts"] += int(len(completion) > capacity)
        counts["retained_generation_tokens"] += len(retained)
        counts["dropped_generation_tokens"] += len(completion) - len(retained)
        rows.append((index, prompt + retained, len(prompt)))
    return rows, counts


def _tensor_batch(rows, device):
    batch_size = len(rows)
    max_len = max((len(sequence) for _, sequence, _ in rows), default=0)
    ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros((batch_size, max_len), dtype=torch.float32)
    for row, (_, sequence, prompt_length) in enumerate(rows):
        length = len(sequence)
        ids[row, :length] = torch.tensor(sequence, dtype=torch.long)
        attention[row, :length] = 1
        mask[row, prompt_length:length] = 1.0
    return {
        "input_ids": ids.to(device),
        "attention_mask": attention.to(device),
        "mask": mask.to(device),
        "weights": torch.ones(batch_size, dtype=torch.float32, device=device),
        "rollout_indices": [index for index, _, _ in rows],
    }


def build_selective_batch(failed, prompt_ids, max_seq_len, device) -> dict:
    """Retain the full prompt followed by the first completion tokens that fit.

    Empty completions are omitted. ``rollout_indices`` retains their original
    indices, and ``selective`` reports omitted/truncated tokens and rollouts.
    The first generated label is predicted from the final prompt position;
    callers align logits with ``[:, :-1]`` and labels/masks with ``[:, 1:]``.
    """
    rows, counts = _prepare_rows(failed, prompt_ids, max_seq_len)
    batch = _tensor_batch(rows, device)
    batch["selective"] = counts
    return batch



def build_counterfactual_batch(batch, null_prompt_ids, max_seq_len, device):
    """Replace only the prompt, retaining exactly the same completion tokens.

    Both branches use their own contiguous positions/attention masks. Labels
    are aligned by generated-token index, never by absolute sequence position.
    """
    null_prompt = list(null_prompt_ids) if null_prompt_ids is not None else []
    if not null_prompt:
        raise ValueError("query-attribution updates require nonempty null_prompt_ids")
    rows = []
    for row, index in enumerate(batch["rollout_indices"]):
        completion = batch["input_ids"][row][batch["mask"][row].bool()].tolist()
        if len(null_prompt) + len(completion) > max_seq_len:
            raise ValueError("null prompt and retained completion exceed max_seq_len")
        rows.append((index, null_prompt + completion, len(null_prompt)))
    return _tensor_batch(rows, device)


def align_counterfactual_log_probs(batch, null_batch, null_log_probs):
    """Map null sampled logp to the conditional branch's prediction positions."""
    result = null_log_probs.new_zeros(batch["mask"][:, 1:].shape)
    for row in range(result.shape[0]):
        with_mask = batch["mask"][row, 1:].bool()
        null_mask = null_batch["mask"][row, 1:].bool()
        if not torch.equal(batch["input_ids"][row, 1:][with_mask],
                           null_batch["input_ids"][row, 1:][null_mask]):
            raise ValueError("counterfactual branches must have identical generated labels")
        result[row, with_mask] = null_log_probs[row, null_mask]
    return result.detach()


@torch.no_grad()
def _query_attribution_snapshot(hf, batch, null_prompt_ids, max_seq_len, settings, base_seed, device):
    """Freeze both branches of the current adapter policy in eval mode."""
    training_flags = [(module, module.training) for module in hf.modules()]
    hf.eval()
    try:
        null_batch = build_counterfactual_batch(batch, null_prompt_ids, max_seq_len, device)
        output = hf(input_ids=null_batch["input_ids"], attention_mask=null_batch["attention_mask"])
        null_log_probs = selected_token_log_probs(
            output.logits[:, :-1], null_batch["input_ids"][:, 1:],
            chunk_size=settings.get("chunk_size", 128),
        )
        del output
        null_log_probs = align_counterfactual_log_probs(batch, null_batch, null_log_probs)
        output = hf(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = output.logits[:, :-1]
        labels, mask = batch["input_ids"][:, 1:], batch["mask"][:, 1:]
        query_delta = selected_token_log_probs(
            logits, labels, chunk_size=settings.get("chunk_size", 128),
        ) - null_log_probs
        # Prompt/padding scores have no semantic meaning; keep them finite zero.
        query_delta = query_delta.masked_fill(~mask.bool(), 0)
        gates, infos = [], []
        for row, original_index in enumerate(batch["rollout_indices"]):
            gate, info = build_selective_gate(
                logits[row:row + 1], labels[row:row + 1], mask[row:row + 1],
                settings, seed=base_seed + original_index,
                query_delta=query_delta[row:row + 1],
            )
            gates.append(gate)
            infos.append(info)
        return torch.cat(gates), infos, null_log_probs
    finally:
        for module, was_training in training_flags:
            module.training = was_training


@contextmanager
def _deterministic_dropout(model):
    # Keep the model in train mode for HF gradient checkpointing. Disabling
    # dropout modules also covers PEFT LoRA dropout. Keep them disabled during
    # backward, since checkpointing can recompute the policy forward there.
    dropout_types = (
        torch.nn.modules.dropout._DropoutNd,
        torch.nn.AlphaDropout,
        torch.nn.FeatureAlphaDropout,
    )
    modules = [(module, module.training) for module in model.modules()
               if isinstance(module, dropout_types)]
    # HF attention implementations can call functional dropout using numeric
    # attributes instead of nn.Dropout. Preserve train mode and temporarily
    # neutralize those rates, including rates read through a shared config.
    rate_names = (
        "dropout", "dropout_p", "dropout_rate", "attention_dropout",
        "hidden_dropout", "hidden_dropout_prob", "attention_probs_dropout_prob",
        "activation_dropout", "residual_dropout", "embedding_dropout",
        "embd_pdrop", "attn_pdrop", "resid_pdrop", "layerdrop",
    )
    rates = []
    seen = set()
    for module in model.modules():
        for owner in (module, getattr(module, "config", None)):
            if owner is None:
                continue
            for name in rate_names:
                identity = (id(owner), name)
                value = getattr(owner, name, None)
                if identity not in seen and isinstance(value, Real) and not isinstance(value, bool):
                    seen.add(identity)
                    rates.append((owner, name, value))
    try:
        for module, _ in modules:
            module.train(False)
        for owner, name, _ in rates:
            setattr(owner, name, 0.0)
        yield
    finally:
        for owner, name, rate in rates:
            setattr(owner, name, rate)
        for module, was_training in modules:
            module.train(was_training)


def _new_metrics():
    metrics = {
        "num_generated_tokens": 0,
        "num_selected_tokens": 0,
        "num_protected_tokens": 0,
    }
    for group in ("generated", "selected", "protected"):
        for statistic in ("p_y", "entropy"):
            metrics[f"{statistic}_sum_{group}"] = 0.0
    return metrics


def _add_gate_metrics(metrics, info):
    for group in ("generated", "selected", "protected"):
        count = info[f"num_{group}_tokens"]
        metrics[f"num_{group}_tokens"] += count
        for statistic in ("p_y", "entropy"):
            metrics[f"{statistic}_sum_{group}"] += (
                info[f"{statistic}_mean_{group}"] * count
            )


def _finish_metrics(metrics):
    result = dict(metrics)
    for group in ("generated", "selected", "protected"):
        count = result[f"num_{group}_tokens"]
        for statistic in ("p_y", "entropy"):
            total = result.pop(f"{statistic}_sum_{group}")
            result[f"{statistic}_mean_{group}"] = total / count if count else 0.0
    generated = result["num_generated_tokens"]
    result["selected_fraction"] = (
        result["num_selected_tokens"] / generated if generated else 0.0
    )
    return result


def selective_kl_update(
    hf, optimizer, prompt_ids, failed, max_seq_len, micro_batch,
    max_grad_norm, kl_weight, settings, device, *, step_seed=None, kl_chunk_size=None,
    null_prompt_ids=None,
) -> dict:
    """Accumulate one equal-rollout-weighted update, with all-position KL.

    ``step_seed + original_rollout_index`` seeds each gate independently of
    microbatch boundaries. No optimizer step is taken for an empty batch, or
    if no token is selected and KL is disabled; optimizer momentum must not
    create an otherwise unrequested update.
    """
    if micro_batch < 1:
        raise ValueError("micro_batch must be positive.")
    if kl_weight < 0:
        raise ValueError("kl_weight must be nonnegative.")
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")
    empty_counts = {
        "input_rollouts": 0, "retained_rollouts": 0, "empty_rollouts": 0,
        "truncated_rollouts": 0, "original_generation_tokens": 0,
        "retained_generation_tokens": 0, "dropped_generation_tokens": 0,
    }
    query_gate = settings.get("gate", {}).get("mode", "").startswith("query_attribution")
    preparation_limit = max_seq_len
    if query_gate and failed:
        if null_prompt_ids is None or not len(null_prompt_ids):
            raise ValueError("query-attribution updates require nonempty null_prompt_ids")
        # Both branches retain the same longest completion prefix that fits.
        preparation_limit -= max(0, len(null_prompt_ids) - len(prompt_ids))
    # An empty failed set is a no-op even when no prompt has been supplied.
    rows, counts = _prepare_rows(failed, prompt_ids, preparation_limit) if failed else ([], empty_counts)
    metrics = _new_metrics()
    explore = settings.get("variant") == "smo_explore"
    gate_settings = smo_explore_gate_settings(settings) if explore else settings
    explore_metrics = {}
    attribution_metrics = {"num_positive_attribution_tokens": 0,
                           **{f"query_delta_sum_{g}": 0.0 for g in ("generated", "selected", "protected")}}
    optimizer.zero_grad(set_to_none=True)
    hf.train()
    total_nl = total_kl = total_loss = 0.0
    update_skipped = True
    grad_norm = 0.0
    try:
        with _deterministic_dropout(hf):
            for start in range(0, len(rows), micro_batch):
                selected_rows = rows[start:start + micro_batch]
                batch = _tensor_batch(selected_rows, device)
                reference_logits = None
                base_seed = int(settings.get("gate", {}).get("seed", 1000)
                                if step_seed is None else step_seed)
                null_log_probs = None
                if query_gate:
                    gate, gate_infos, null_log_probs = _query_attribution_snapshot(
                        hf, batch, null_prompt_ids, max_seq_len, gate_settings, base_seed, device,
                    )
                if kl_weight > 0 or explore:
                    with torch.no_grad(), hf.disable_adapter():
                        reference = hf(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                        )
                        reference_logits = reference.logits[:, :-1, :].detach()
                        del reference
                output = hf(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                policy_logits = output.logits[:, :-1, :]
                labels = batch["input_ids"][:, 1:]
                mask = batch["mask"][:, 1:]
                if not query_gate:
                    gates, gate_infos = [], []
                    for row, original_index in enumerate(batch["rollout_indices"]):
                        row_gate, info = build_selective_gate(
                            policy_logits[row:row + 1], labels[row:row + 1],
                            mask[row:row + 1], gate_settings, seed=base_seed + original_index,
                        )
                        gates.append(row_gate)
                        gate_infos.append(info)
                    gate = torch.cat(gates, dim=0)
                batch_selected_tokens = 0
                for info in gate_infos:
                    _add_gate_metrics(metrics, info)
                    batch_selected_tokens += info["num_selected_tokens"]
                    if query_gate:
                        attribution_metrics["num_positive_attribution_tokens"] += info["num_positive_attribution_tokens"]
                        for group in ("generated", "selected", "protected"):
                            attribution_metrics[f"query_delta_sum_{group}"] += (
                                info[f"query_delta_mean_{group}"] * info[f"num_{group}_tokens"]
                            )
                if explore:
                    negative, negative_info = smo_explore_negative_loss(
                        policy_logits, reference_logits, labels, mask,
                        batch["weights"], settings, gate=gate,
                    )
                    for key in ("pool_size_mean", "destination_entropy_mean",
                                "sampled_scale_mean_selected"):
                        explore_metrics[key] = explore_metrics.get(key, 0.0) + (
                            negative_info.get(key, 0.0) * batch_selected_tokens
                        )
                else:
                    negative, _ = selective_negative_loss(
                        policy_logits, labels, mask, batch["weights"], settings, gate=gate,
                        collect_gate_stats=False,
                        null_log_probs=(null_log_probs if settings.get("variant") == "query_delta_smo" else None),
                    )
                if kl_weight > 0:
                    anchor, _ = selective_kl_loss(
                        policy_logits, reference_logits, mask, batch["weights"],
                        chunk_size=int(settings.get("chunk_size", 128)
                                       if kl_chunk_size is None else kl_chunk_size),
                    )
                else:
                    anchor = negative.new_zeros(())
                combined = negative + kl_weight * anchor
                rollout_weight = len(selected_rows) / len(rows)
                # Checkpoint inputs retain only what backward still needs.
                # Local references must not keep both full-vocabulary outputs
                # alive after their losses finish backward into the decoder.
                del reference_logits, policy_logits, output
                if batch_selected_tokens or kl_weight > 0:
                    (combined * rollout_weight).backward()
                    update_skipped = False
                total_nl += float(negative.detach().item()) * rollout_weight
                total_kl += float(anchor.detach().item()) * rollout_weight
                total_loss += float(combined.detach().item()) * rollout_weight
                del negative, anchor, combined
            if not update_skipped:
                trainable = [p for p in hf.parameters() if p.requires_grad]
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    trainable, max_norm=max_grad_norm,
                ).item())
                optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
        hf.eval()
    diagnostics = {
        **counts, **_finish_metrics(metrics),
        "gate_mode": settings.get("gate", {}).get("mode", "entropy"),
        "variant": settings.get("variant", "selective_bounded"),
        "alpha": float(settings.get("alpha", 0.5)),
        "update_skipped": update_skipped,
        "grad_norm_before_clip": grad_norm,
    }
    if query_gate:
        diagnostics["num_positive_attribution_tokens"] = attribution_metrics["num_positive_attribution_tokens"]
        diagnostics["null_prompt_tokens"] = len(null_prompt_ids or [])
        diagnostics["null_reference"] = "frozen_pre_update_adapter_eval_same_generated_prefix"
        for group in ("generated", "selected", "protected"):
            count = metrics[f"num_{group}_tokens"]
            diagnostics[f"query_delta_mean_{group}"] = (
                attribution_metrics[f"query_delta_sum_{group}"] / count if count else 0.0
            )
    if settings.get("variant") == "query_delta_smo":
        diagnostics["delta_temperature"] = float(settings.get("delta_temperature", 1.0))
    if explore:
        count = metrics["num_selected_tokens"]
        diagnostics.update({key: value / count if count else 0.0
                            for key, value in explore_metrics.items()})
        diagnostics["kappa"] = float(settings.get("kappa", 1.0))
    return {"loss": total_loss, "nl": total_nl, "kl": total_kl,
            "selective": diagnostics}
